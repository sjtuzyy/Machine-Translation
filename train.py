"""Train a bidirectional English/Chinese Transformer on the prepared mixed corpus."""

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from english_vocabulary import iter_parallel_pairs, pack_training_words
from model import TransformerMT
from project_paths import DATA_DIR, RUN_COMPLETE, RUN_DIR, create_run_dir, load_mixed_manifest
from tokenizer import DIRECTIONS, PAD, Tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Prepared mixed English/Chinese corpus")
    parser.add_argument("--output-dir", default=str(RUN_DIR.parent),
                        help="Parent directory for a new timestamped training run (default: runs/)")
    parser.add_argument("--train-limit", type=int, help="Random subset size; default: full split")
    parser.add_argument("--valid-limit", type=int, help="Random subset size; default: full split")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50, metavar="BATCHES",
                        help="Update the progress bar loss every N batches (also the first and last)")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--max-len", type=int, default=96, help="Includes BOS and EOS")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2, help="Number of layers on each side")
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Cross-entropy label smoothing during training (e.g. 0.1)")
    parser.add_argument("--init-from", type=Path,
                        help="Initialize weights and tokenizer from an existing best.pt for domain fine-tuning")
    parser.add_argument("--extra-data", type=Path,
                        help="Optional extra parallel corpus (.jsonl with src/tgt or .tsv en\\tzh) to mix into training")
    parser.add_argument("--extra-repeat", type=int, default=1,
                        help="Repeat factor for --extra-data pairs during domain adaptation")
    parser.add_argument("--lr", type=float, default=0.0012, help="Peak AdamW learning rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU worker threads")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.log_every < 1:
        parser.error("--log-every must be at least 1.")
    sizes = (args.epochs, args.batch_size, args.vocab_size, args.d_model, args.nhead,
             args.layers, args.dim_feedforward, args.threads, args.extra_repeat)
    if min(sizes) < 1 or args.max_len < 4 or args.d_model % args.nhead:
        parser.error("Use positive sizes, max-len >= 4 and a d-model divisible by nhead.")
    if args.vocab_size <= 262:
        parser.error("Vocabulary must fit 256 byte pieces, 6 special symbols and the corpus alphabet.")
    if not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing < 0.5 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("dropout must be in [0, 1), label-smoothing in [0, 0.5), and lr must be finite and positive.")
    if any(limit is not None and limit < 1 for limit in (args.train_limit, args.valid_limit)):
        parser.error("Subset sizes must be positive.")
    return args


def read_pairs(path, limit, seed, split_info=None):
    return list(iter_parallel_pairs(path, limit, seed, split_info))


def read_extra_pairs(path: Path) -> list[tuple[str, str]]:
    """Read custom domain parallel pairs from .jsonl ({src, tgt}) or .tsv (en\\tzh)."""
    pairs: list[tuple[str, str]] = []
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if suffix == ".jsonl":
                row = json.loads(stripped)
                en, zh = str(row.get("src", "")).strip(), str(row.get("tgt", "")).strip()
            else:
                parts = stripped.split("\t")
                if len(parts) < 2:
                    continue
                en, zh = parts[0].strip(), parts[1].strip()
            if en and zh:
                pairs.append((en, zh))
    if not pairs:
        raise ValueError(f"No valid parallel pairs found in {path}.")
    return pairs


def encode_pairs(pairs, tokenizer, max_len, *, description=None):
    """Tokenize each side once, then make two examples per parallel sentence pair."""
    examples = {direction: [] for direction in DIRECTIONS}
    for english, chinese in tqdm(pairs, desc=description, unit="pair", disable=description is None,
                                 file=sys.stdout, dynamic_ncols=True, ascii=True, mininterval=0.5):
        en = tokenizer.encode(english, max_len)
        zh = tokenizer.encode(chinese, max_len)
        examples["en-zh"].append((torch.tensor(tokenizer.tag_source(en, "zh", max_len)), torch.tensor(zh)))
        examples["zh-en"].append((torch.tensor(tokenizer.tag_source(zh, "en", max_len)), torch.tensor(en)))
    return examples


def batches(examples, batch_size, rng=None):
    # Shuffle before forming local length buckets so batch neighbours change each epoch.
    order = list(range(len(examples)))
    if rng is not None:
        rng.shuffle(order)
    grouped = []
    pool_size = batch_size * 32
    for offset in range(0, len(order), pool_size):
        pool = order[offset:offset + pool_size]
        pool.sort(key=lambda i: max(len(seq) for seq in examples[i]))
        grouped.extend(pool[i:i + batch_size] for i in range(0, len(pool), batch_size))
    if rng is not None:
        rng.shuffle(grouped)
    for indices in grouped:
        src, tgt = zip(*(examples[i] for i in indices))
        token_count = sum(len(seq) - 1 for seq in tgt)
        yield (pad_sequence(src, batch_first=True, padding_value=PAD),
               pad_sequence(tgt, batch_first=True, padding_value=PAD), token_count)


def lr_factor(step, total_steps):
    warmup = max(1, min(400, total_steps // 20))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def run_epoch(model, data, device, use_bf16, optimizer=None, scheduler=None, *,
              description=None, total_batches=None, log_every=50, label_smoothing=0.0):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    tokens = 0
    smoothing = label_smoothing if training else 0.0
    with torch.set_grad_enabled(training), tqdm(
        data, total=total_batches, desc=description, unit="batch", disable=description is None,
        file=sys.stdout, dynamic_ncols=True, ascii=True, mininterval=0.5, miniters=1,
    ) as progress:
        for step, (src, tgt, count) in enumerate(progress, 1):
            src, tgt = src.to(device), tgt.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext():
                logits = model(src, tgt[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), tgt[:, 1:].reshape(-1),
                                       ignore_index=PAD, reduction="sum", label_smoothing=smoothing)
            if training:
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                learning_rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
            total_loss += loss.detach()
            tokens += count
            if description and (step == 1 or step % log_every == 0 or step == total_batches):
                status = f"NLL={total_loss.item() / tokens:.4f}"
                if training:
                    status += f", lr={learning_rate:.3g}"
                progress.set_postfix_str(status, refresh=False)
    return total_loss.item() / tokens


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA build of PyTorch or use --device cpu.")
    # TransformerEncoder may use a fused eval path incompatible with CUDA autocast.
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if use_bf16:
        torch.backends.mha.set_fastpath_enabled(False)
    root = Path(args.data_dir)
    print(f"Reading training and validation data from {root} (device={device}) ...", flush=True)
    manifest = load_mixed_manifest(root)
    output = create_run_dir(Path(args.output_dir))
    print(f"Training output directory: {output}", flush=True)
    splits = manifest.get("splits", {})
    train_pairs = read_pairs(root / "train.jsonl", args.train_limit, args.seed, splits.get("train"))
    if args.extra_data is not None:
        extra_pairs = read_extra_pairs(args.extra_data)
        print(f"Mixing {len(extra_pairs):,} extra domain pairs x{args.extra_repeat} from {args.extra_data}", flush=True)
        train_pairs.extend(extra_pairs * args.extra_repeat)
    english_words_zlib = pack_training_words(train_pairs)
    valid_pairs = read_pairs(root / "valid.jsonl", args.valid_limit, args.seed, splits.get("valid"))
    corpus = {key: manifest[key] for key in ("dataset", "config", "revision", "source_language",
                                              "target_language") if key in manifest}
    corpus["splits"] = {key: {"sha256": item["sha256"]} for key, item in splits.items() if item.get("sha256")}
    try:
        corpus["data_dir_from_checkpoint"] = Path(os.path.relpath(root.resolve(), output.resolve())).as_posix()
    except ValueError:  # Distinct Windows drive letters cannot form a relative path.
        corpus["data_dir_from_checkpoint"] = str(root.resolve())
    # Build all candidate artifacts together. A failed run leaves the prior best
    # checkpoint usable, including its exact tokenizer serialized inside it.
    with tempfile.TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        tok_path = stage / "tokenizer.model"
        init_state = None
        if args.init_from is not None:
            print(f"Initializing weights and tokenizer from {args.init_from} ...", flush=True)
            init_state = torch.load(args.init_from, map_location="cpu", weights_only=True)
            tokenizer_bytes = init_state["tokenizer_bytes"]
            tok_path.write_bytes(tokenizer_bytes)
            tokenizer = Tokenizer(tokenizer_bytes)
            config = dict(init_state["model_config"])
            max_len = config["max_len"]
        else:
            print(f"Fitting SentencePiece on {len(train_pairs):,} training pairs ...", flush=True)
            tokenizer = Tokenizer.train((s for pair in train_pairs for s in pair), tok_path, args.vocab_size)
            tokenizer_bytes = tok_path.read_bytes()
            max_len = args.max_len
            config = dict(vocab_size=tokenizer.vocab_size, d_model=args.d_model, nhead=args.nhead,
                          num_layers=args.layers, dim_feedforward=args.dim_feedforward,
                          dropout=args.dropout, max_len=max_len,
                          blocked_token_ids=list(tokenizer.target_ids.values()))
        directional_train = encode_pairs(train_pairs, tokenizer, max_len, description="Encode train")
        train_set = directional_train["en-zh"] + directional_train["zh-en"]
        valid_set = encode_pairs(valid_pairs, tokenizer, max_len, description="Encode valid")
        model = TransformerMT(**config).to(device)
        if init_state is not None:
            model.load_state_dict(init_state["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
        train_batches = math.ceil(len(train_set) / args.batch_size)
        total_steps = args.epochs * train_batches
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, total_steps))
        print(f"Device={device} train_pairs={len(train_pairs)} train_examples={len(train_set)} "
              f"valid_pairs={len(valid_pairs)} "
              f"vocab={tokenizer.vocab_size} parameters={sum(p.numel() for p in model.parameters()):,}",
              flush=True)
        best_loss, history = math.inf, []
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            label = f"Epoch {epoch}/{args.epochs}"
            training = batches(train_set, args.batch_size, random.Random(args.seed + epoch))
            train_loss = run_epoch(model, training, device, use_bf16, optimizer, scheduler,
                                   description=f"{label} train", total_batches=train_batches,
                                   log_every=args.log_every, label_smoothing=args.label_smoothing)
            # Equal weight for each direction, even if the two target languages
            # have different average BPE lengths.
            valid_by_direction = {
                direction: run_epoch(model, batches(split, args.batch_size), device, use_bf16,
                                     description=f"{label} valid {direction}",
                                     total_batches=math.ceil(len(split) / args.batch_size),
                                     log_every=args.log_every)
                for direction, split in valid_set.items()
            }
            valid_loss = sum(valid_by_direction.values()) / len(valid_by_direction)
            if not math.isfinite(train_loss) or not math.isfinite(valid_loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}.")
            record = dict(epoch=epoch, train_loss=train_loss, valid_loss=valid_loss,
                          valid_by_direction=valid_by_direction,
                          seconds=round(time.monotonic() - start, 2))
            history.append(record)
            if valid_loss < best_loss:
                best_loss = valid_loss
                checkpoint = dict(model=model.state_dict(), model_config=config, epoch=epoch,
                                  valid_loss=valid_loss, tokenizer_bytes=tokenizer_bytes,
                                  english_training_words_zlib=english_words_zlib,
                                  args={**vars(args), "output_dir": str(output)},
                                  train_size=len(train_pairs), valid_size=len(valid_pairs),
                                  train_examples=len(train_set), valid_by_direction=valid_by_direction,
                                  directions=list(DIRECTIONS), corpus=corpus)
                torch.save(checkpoint, stage / "best.pt")
                os.replace(stage / "best.pt", output / "best.pt")
                if tok_path.exists():
                    os.replace(tok_path, output / "tokenizer.model")
                print(f"Saved new best checkpoint: {output / 'best.pt'} (valid NLL {best_loss:.4f})", flush=True)
            (stage / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            os.replace(stage / "history.json", output / "history.json")
            print(f"epoch {epoch:02d}  train NLL {train_loss:.4f}  valid mean {valid_loss:.4f} "
                  f"(en-zh {valid_by_direction['en-zh']:.4f}, zh-en {valid_by_direction['zh-en']:.4f})  "
                  f"{record['seconds']} s", flush=True)
    # Automatic checkpoint selection can now use this run and its final history.
    (output / RUN_COMPLETE).touch()
    print(f"Best validation NLL {best_loss:.4f}, checkpoint {output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    train(parse_args())
