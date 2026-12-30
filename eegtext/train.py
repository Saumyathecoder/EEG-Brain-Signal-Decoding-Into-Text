"""Teacher forcing is restricted to fitting and validation loss."""

import math
import platform
import random

import numpy as np
import torch
import transformers

from .batch import batches, labels, signals
from .model import BrainTranslator, language_model
from .records import describe, fresh, partition, read_records, save_json


def train(
    data,
    out,
    *,
    source="tiny",
    epochs=10,
    batch=8,
    lr=0.002,
    bart_lr=None,
    patience=3,
    seed=42,
    split="sentence",
    device="cpu",
    condition="signal",
):
    if min(batch, epochs, patience) < 1 or seed < 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Use positive counts and learning rate, and a nonnegative seed")
    if bart_lr is None:
        bart_lr = lr if source == "tiny" else 0.0
    if not math.isfinite(bart_lr) or bart_lr < 0 or (source == "tiny" and bart_lr == 0):
        raise ValueError("BART learning rate must be nonnegative and positive for a random model")
    fresh(out)
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(1)
    rows, layout, stamp = read_records(data)
    parts = partition(rows, split, seed)
    tok, bart = language_model(source, (r.text for r in parts["train"]))
    limit = bart.config.max_position_embeddings
    if max(r.words for r in rows) > limit:
        raise ValueError(f"Input exceeds BART limit of {limit} words")
    model = BrainTranslator(layout[0], bart).to(device)
    groups = [
        {"params": [p for k, p in model.named_parameters() if not k.startswith("bart.")], "lr": lr}
    ]
    if bart_lr:
        groups.append({"params": bart.parameters(), "lr": bart_lr})
    else:
        bart.requires_grad_(False)
    optim = torch.optim.AdamW(groups)
    tok.save_pretrained(out / "tokenizer")
    config = {
        "source": source,
        "epochs": epochs,
        "batch": batch,
        "lr": lr,
        "bart_lr": bart_lr,
        "patience": patience,
        "seed": seed,
        "split": split,
        "device": device,
        "condition": condition,
    }
    save_json(
        out / "training.json",
        {
            "config": config,
            "layout": layout,
            "data_sha256": stamp,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
            },
            "partitions": describe(parts),
        },
    )

    def epoch(subset, training):
        model.train(training)
        if not bart_lr:
            bart.eval()
        order = list(subset)
        if training:
            random.shuffle(order)
        total, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for block in batches(order, batch):
                eeg, mask = signals(block, device, condition, seed)
                target = labels(block, tok, device, limit)
                if training:
                    optim.zero_grad(set_to_none=True)
                loss = model(eeg, mask, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optim.step()
                n = (target != -100).sum().item()
                total += loss.item() * n
                count += n
        return total / count

    best = float("inf")
    history = []
    for step in range(1, epochs + 1):
        fit = epoch(parts["train"], True)
        dev = epoch(parts["dev"], False)
        history.append({"epoch": step, "train_nll": fit, "dev_nll": dev})
        print(f"Epoch {step:3d}  train NLL {fit:.4f}  dev NLL {dev:.4f}", flush=True)
        if dev < best:
            best, best_epoch = dev, step
            temp = out / "best.tmp"
            torch.save(
                {
                    "state": model.state_dict(),
                    "bart_config": bart.config.to_dict(),
                    "epoch": step,
                    "layout": layout,
                    "config": config,
                    "data_sha256": stamp,
                },
                temp,
            )
            temp.replace(out / "best.pt")
        save_json(out / "history.json", {"best_epoch": best_epoch, "history": history})
        if step - best_epoch >= patience:
            break
    return history
