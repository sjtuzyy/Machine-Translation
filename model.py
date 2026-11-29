"""Batch-first Transformer encoder-decoder for translation."""

import math

import torch
from torch import Tensor, nn

from tokenizer import BOS, EOS, PAD


class TransformerMT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 512,
                 dropout: float = 0.1, max_len: int = 128,
                 blocked_token_ids: list[int] | None = None):
        super().__init__()
        if num_layers < 1 or max_len < 2 or vocab_size <= EOS:
            raise ValueError("Invalid layer count, sequence limit, or vocabulary size.")
        self.max_len = max_len
        self.blocked_tokens = [PAD, BOS, *(blocked_token_ids or [])]
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        angles = positions * frequencies
        table = torch.empty(max_len, d_model)
        table[:, 0::2] = torch.sin(angles)
        table[:, 1::2] = torch.cos(angles[:, :d_model // 2])
        self.register_buffer("positions", table, persistent=False)
        causal = torch.ones(max_len, max_len, dtype=torch.bool).triu(1)
        self.register_buffer("causal_mask", causal, persistent=False)

        layer_options = dict(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                             dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer_options),
                                             num_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer_options),
                                             num_layers)
        self.output = nn.Linear(d_model, vocab_size, bias=False)
        self.output.weight = self.embedding.weight
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()

    def _embed(self, tokens: Tensor) -> Tensor:
        if tokens.size(1) > self.max_len:
            raise ValueError(f"Sequence exceeds model limit of {self.max_len} tokens.")
        return self.dropout(self.embedding(tokens) * self.scale + self.positions[:tokens.size(1)])

    def _decode(self, prefix: Tensor, memory: Tensor, src_padding: Tensor,
                tgt_padding: Tensor | None = None) -> Tensor:
        length = prefix.size(1)
        return self.decoder(
            self._embed(prefix), memory,
            tgt_mask=self.causal_mask[:length, :length], tgt_is_causal=True,
            tgt_key_padding_mask=tgt_padding, memory_key_padding_mask=src_padding,
        )

    def forward(self, src: Tensor, tgt_in: Tensor) -> Tensor:
        """Teacher forcing: tgt_in starts with BOS and excludes the final label."""
        src_padding = src.eq(PAD)
        memory = self.encoder(self._embed(src), src_key_padding_mask=src_padding)
        return self.output(self._decode(tgt_in, memory, src_padding, tgt_in.eq(PAD)))

    @staticmethod
    def _apply_repetition_penalty(logits: Tensor, history: Tensor, penalty: float) -> Tensor:
        """Discourage repeating tokens already generated in each sequence."""
        if penalty <= 1.0 or history.size(1) <= 1:
            return logits
        prev = history[:, 1:]  # exclude BOS
        gathered = logits.gather(1, prev)
        penalized = torch.where(gathered > 0, gathered / penalty, gathered * penalty)
        return logits.scatter(1, prev, penalized)

    @torch.inference_mode()
    def generate(self, src: Tensor, max_len: int | None = None, beam_size: int = 1,
                 repetition_penalty: float = 1.0) -> Tensor:
        """Greedy (1) or beam decoding (>1). Call eval() first to disable dropout."""
        limit = self.max_len if max_len is None else max_len
        if not 2 <= limit <= self.max_len:
            raise ValueError(f"Generation length must be in [2, {self.max_len}].")
        if not 1 <= beam_size <= self.output.out_features - len(self.blocked_tokens) - 1:
            raise ValueError("Beam size must be positive and fit the content vocabulary.")
        if repetition_penalty < 1.0 or not math.isfinite(repetition_penalty):
            raise ValueError("repetition_penalty must be finite and >= 1.0.")
        src_padding = src.eq(PAD)
        memory = self.encoder(self._embed(src), src_key_padding_mask=src_padding)
        if beam_size > 1:
            return self._beam_search(memory, src_padding, limit, beam_size, repetition_penalty)
        tokens = src.new_full((src.size(0), limit), PAD)
        tokens[:, 0] = BOS
        finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for step in range(1, limit):
            if step == limit - 1:
                tokens[:, step] = torch.where(finished, PAD, EOS)
                break
            hidden = self._decode(tokens[:, :step], memory, src_padding)
            logits = self._apply_repetition_penalty(self.output(hidden[:, -1]), tokens[:, :step], repetition_penalty)
            logits[:, self.blocked_tokens] = -torch.inf
            next_token = logits.argmax(dim=-1).masked_fill(finished, PAD)
            tokens[:, step] = next_token
            finished = finished | next_token.eq(EOS)
            if finished.all():
                break
        return tokens[:, :step + 1]

    def _beam_search(self, memory: Tensor, src_padding: Tensor, limit: int, width: int,
                     repetition_penalty: float = 1.0) -> Tensor:
        """Rank completions by log P(y|x) / ((5 + length) / 6)^0.6, counting EOS."""
        batch = memory.size(0)
        device = memory.device
        rows = torch.arange(batch, device=device)
        memory = memory.repeat_interleave(width, dim=0)
        src_padding = src_padding.repeat_interleave(width, dim=0)
        live = torch.full((batch, width, 1), BOS, device=device, dtype=torch.long)
        scores = torch.full((batch, width), -torch.inf, device=device)
        scores[:, 0] = 0
        best = live.new_full((batch, limit), PAD)
        best_scores = scores.new_full((batch,), -torch.inf)
        max_penalty = ((5 + limit - 1) / 6) ** 0.6

        for step in range(1, limit):
            flat_live = live.flatten(0, 1)
            hidden = self._decode(flat_live, memory, src_padding)
            logits = self._apply_repetition_penalty(self.output(hidden[:, -1]).float(), flat_live, repetition_penalty)
            log_probs = logits.log_softmax(dim=-1)
            candidates = scores.unsqueeze(-1) + log_probs.view(batch, width, -1)
            eos_score, eos_parent = candidates[:, :, EOS].max(dim=1)
            eligible = torch.ones_like(eos_score, dtype=torch.bool)
            if step < limit - 1:
                candidates[:, :, [*self.blocked_tokens, EOS]] = -torch.inf
                scores, choices = candidates.flatten(1).topk(width)
                # Close a beam when EOS ranks among the best width candidates.
                eligible = eos_score >= scores[:, -1]

            normalized = eos_score / (((5 + step) / 6) ** 0.6)
            improved = eligible & (normalized > best_scores)
            best_scores = torch.where(improved, normalized, best_scores)
            best[:, :step] = torch.where(improved[:, None], live[rows, eos_parent], best[:, :step])
            best[:, step] = torch.where(improved, EOS, best[:, step])
            # Future log probabilities are nonpositive. Even a cost-free suffix
            # cannot beat this upper bound at the maximum permitted length.
            if step == limit - 1 or (best_scores >= scores[:, 0] / max_penalty).all():
                break
            vocab_size = candidates.size(-1)
            parent = choices // vocab_size
            next_token = choices % vocab_size
            live = torch.cat((live[rows[:, None], parent], next_token.unsqueeze(-1)), dim=2)
        return best[:, :step + 1]
