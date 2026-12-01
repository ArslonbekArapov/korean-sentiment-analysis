"""Train a transformer sentiment classifier on NSMC with a plain PyTorch loop.

Two modes:
  --pretrained beomi/KcELECTRA-base-v2022   fine-tune a pretrained Korean model
                                            (needs Hugging Face access; GPU recommended)
  --from-scratch                            train a WordPiece tokenizer + small BERT
                                            from random weights (runs on a laptop CPU)

Both modes save with `save_pretrained`, so `ksent.predict` loads either the same way.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import load_nsmc, train_val_split
from .metrics import classification_report_dict


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts, self.labels = list(texts), list(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


def make_collate(tokenizer, max_len: int):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc
    return collate


def build_scratch_tokenizer(texts, vocab_size: int, out_dir: Path):
    """Train a WordPiece tokenizer on the training texts only (no test leakage)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation()])
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=specials, min_frequency=2)
    tok.train_from_iterator(texts, trainer=trainer)
    cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )
    fast.save_pretrained(out_dir)
    return fast


def build_model_and_tokenizer(args, train_texts, out_dir: Path):
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertConfig,
        BertForSequenceClassification,
    )

    id2label = {0: "negative", 1: "positive"}
    label2id = {v: k for k, v in id2label.items()}
    if args.pretrained:
        tokenizer = AutoTokenizer.from_pretrained(args.pretrained)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.pretrained, num_labels=2, id2label=id2label, label2id=label2id
        )
        return model, tokenizer

    tokenizer = build_scratch_tokenizer(train_texts, args.vocab_size, out_dir)
    config = BertConfig(
        vocab_size=tokenizer.vocab_size, hidden_size=args.hidden, num_hidden_layers=args.layers,
        num_attention_heads=args.heads, intermediate_size=args.hidden * 4,
        max_position_embeddings=args.max_len + 2, num_labels=2, id2label=id2label, label2id=label2id,
        pad_token_id=tokenizer.pad_token_id, hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
    )
    return BertForSequenceClassification(config), tokenizer


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for batch in loader:
        y = batch.pop("labels")
        logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a transformer sentiment classifier")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pretrained", help="Hugging Face model id to fine-tune")
    mode.add_argument("--from-scratch", action="store_true", help="small BERT from random init")
    ap.add_argument("--train", default="data/raw/ratings_train.txt")
    ap.add_argument("--test", default="data/raw/ratings_test.txt")
    ap.add_argument("--out", default="artifacts/transformer")
    ap.add_argument("--limit", type=int, default=None, help="use only N training rows")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 5e-4 scratch / 3e-5 pretrained")
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--vocab-size", type=int, default=16000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr or (3e-5 if args.pretrained else 5e-4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_df, val_df = train_val_split(load_nsmc(args.train))
    if args.limit:
        train_df = train_df.sample(n=min(args.limit, len(train_df)), random_state=0)
    test_df = load_nsmc(args.test, dedupe=False)

    model, tokenizer = build_model_and_tokenizer(args, train_df["text"].tolist(), out)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params/1e6:.1f}M train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    collate = make_collate(tokenizer, args.max_len)
    train_loader = DataLoader(TextDataset(train_df.text, train_df.label), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(TextDataset(val_df.text, val_df.label), batch_size=256, collate_fn=collate)
    test_loader = DataLoader(TextDataset(test_df.text, test_df.label), batch_size=256, collate_fn=collate)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = args.epochs * len(train_loader)
    warmup = max(1, int(0.06 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: s / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
    )

    history, best_f1, t0 = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); sched.step(); optim.zero_grad()
            running += loss.item()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {running/step:.4f} ({time.time()-t0:.0f}s)", flush=True)
        prob, y = predict_probs(model, val_loader, device)
        val = classification_report_dict(y, (prob >= 0.5).astype(int), prob)
        history.append({"epoch": epoch, "train_loss": round(running / len(train_loader), 4), "val_accuracy": val["accuracy"], "val_f1": val["f1"]})
        print(history[-1], flush=True)
        if val["f1"] > best_f1:  # keep the best epoch by validation F1 (early-stopping style)
            best_f1 = val["f1"]
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)

    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    results = {
        "model": args.pretrained or f"bert-scratch-{args.layers}L-{args.hidden}H",
        "params_millions": round(n_params / 1e6, 2), "device": str(device),
        "train_rows": len(train_df), "epochs": args.epochs, "lr": lr, "max_len": args.max_len,
        "train_seconds": round(time.time() - t0, 1), "history": history,
    }
    for name, loader in (("validation", val_loader), ("test", test_loader)):
        prob, y = predict_probs(model, loader, device)
        results[name] = classification_report_dict(y, (prob >= 0.5).astype(int), prob)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
