"""Lazy-loaded bidirectional OPUS-MT translator compatible with web_translation."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import torch

from tokenizer import DIRECTIONS


class BidirectionalOpusTranslator:
    """Loads Helsinki-NLP OPUS-MT en-zh / zh-en models on demand with larger academic token budgets."""

    max_source_tokens = 256
    max_target_tokens = 384

    def __init__(self, device: str = "auto", offline: bool = False):
        self.device_choice = device
        self.offline = offline
        self._models: dict[str, tuple] = {}
        self._lock = Lock()

    def english_training_vocabulary(self):
        return None

    def _get(self, direction: str):
        if direction not in DIRECTIONS:
            raise ValueError(f"Unknown translation direction: {direction!r}")
        with self._lock:
            if direction in self._models:
                return self._models[direction]
            from huggingface_hub import snapshot_download
            from transformers import MarianMTModel, MarianTokenizer

            from evaluate_pretrained import FILES, MODELS
            from project_paths import checksum

            repo_id = f"Helsinki-NLP/opus-mt-{direction}"
            revision, expected_hash = MODELS[direction]
            folder = Path(snapshot_download(
                repo_id, revision=revision, allow_patterns=list(FILES), local_files_only=self.offline,
            ))
            if checksum(folder / "pytorch_model.bin") != expected_hash:
                raise ValueError(f"Unexpected SHA-256 for {repo_id}@{revision}.")
            device = torch.device(
                ("cuda" if torch.cuda.is_available() else "cpu")
                if self.device_choice == "auto" else self.device_choice
            )
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            tokenizer = MarianTokenizer.from_pretrained(folder)
            model = MarianMTModel.from_pretrained(folder, dtype=dtype).to(device).eval()
            tag = ">>cmn_Hans<<" if direction == "en-zh" else ""
            self._models[direction] = (model, tokenizer, device, tag)
            return self._models[direction]

    def count_source_tokens(self, text: str, direction: str) -> int:
        _, tokenizer, _, tag = self._get(direction)
        formatted = f"{tag} {text}" if tag else text
        return len(tokenizer(formatted, add_special_tokens=False, verbose=False)["input_ids"])

    @torch.inference_mode()
    def translate(self, texts: list[str], batch_size: int, beam_size: int,
                  direction: str = "zh-en") -> list[str]:
        if min(batch_size, beam_size) < 1:
            raise ValueError("Batch size and beam size must be positive.")
        model, tokenizer, device, tag = self._get(direction)
        non_empty = [i for i, t in enumerate(texts) if t.strip()]
        if not non_empty:
            return [""] * len(texts)
        inputs = [f"{tag} {texts[i]}" if tag else texts[i] for i in non_empty]
        ids = tokenizer(inputs, add_special_tokens=False, verbose=False)["input_ids"]
        limit = self.max_source_tokens
        encoded = [tokens[:limit - 1] + [tokenizer.eos_token_id] for tokens in ids]
        order = sorted(range(len(encoded)), key=lambda k: len(encoded[k]))
        outputs = [""] * len(texts)
        for start in range(0, len(order), batch_size):
            batch_positions = order[start:start + batch_size]
            batch = tokenizer.pad({"input_ids": [encoded[k] for k in batch_positions]}, return_tensors="pt")
            sequences = model.generate(
                **batch.to(device),
                num_beams=beam_size,
                max_length=self.max_target_tokens,
                length_penalty=0.6,
                no_repeat_ngram_size=4,
                do_sample=False,
            ).cpu()
            decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)
            for pos, text in zip(batch_positions, decoded, strict=True):
                outputs[non_empty[pos]] = text.strip()
        return outputs
