"""Free generation and diagnostic controls on exactly the same held-out items."""

import json

import numpy as np
import torch
from sacrebleu.metrics import BLEU, CHRF

from .batch import CONDITIONS, batches, collate, decode, signals
from .model import restore
from .records import describe, fresh, key, partition, read_records, save_json, validate


def edits(a, b):
    """Levenshtein distance using only two rows of working space."""
    row = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        prev, row = row, [i]
        for j, other in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (token != other)))
    return row[-1]


def score(refs, hyps):
    words = [key(t).split() for t in refs]
    errors = np.array([edits(r, key(h).split()) for r, h in zip(words, hyps, strict=True)])
    counts = np.array([len(w) for w in words])
    bleu = BLEU(effective_order=True)
    chrf = CHRF()
    metrics = {
        "wer": float(errors.sum() / counts.sum()),
        "exact": float(np.mean([key(r) == key(h) for r, h in zip(refs, hyps, strict=True)])),
        "bleu": bleu.corpus_score(hyps, [refs]).score,
        "chrf": chrf.corpus_score(hyps, [refs]).score,
        "distinct_outputs": len(set(hyps)),
        "empty_outputs": hyps.count(""),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }
    return metrics, errors, counts


def paired_gain(groups, control, signal, counts, seed, draws=2000):
    """Control WER minus signal WER, in percentage points. Resample whole groups."""
    _, ids = np.unique(groups, return_inverse=True)
    deltas = np.bincount(ids, weights=control - signal)
    totals = np.bincount(ids, weights=counts)
    n = len(totals)
    result = {"gain_pp": float(100 * deltas.sum() / totals.sum()), "units": n, "ci95_pp": None}
    if n >= 2:
        rng = np.random.default_rng(seed)
        values = []
        for start in range(0, draws, 64):
            picks = rng.integers(n, size=(min(64, draws - start), n))
            values.extend(100 * deltas[picks].sum(1) / totals[picks].sum(1))
        result["ci95_pp"] = np.quantile(values, [0.025, 0.975]).tolist()
    return result


def generate(model, tok, rows, batch, device, condition, seed, max_tokens):
    outputs = []
    for block in batches(rows, batch):
        eeg, mask = signals(block, device, condition, seed)
        outputs.extend(decode(model.generate(eeg, mask, max_tokens), tok))
    return outputs


def evaluate(data, run, out, *, batch=8, device="cpu", max_tokens=64):
    if batch < 1 or max_tokens < 1:
        raise ValueError("Use positive batch and generation limits")
    if device == "cpu":
        torch.set_num_threads(1)
    records, layout, stamp = read_records(data)
    model, tok, state = restore(run, device)
    if state["data_sha256"] != stamp or layout != state["layout"]:
        raise ValueError("Input data differ from training. Refusing to reuse the split.")
    cfg = state["config"]
    parts = partition(records, cfg["split"], cfg["seed"])
    manifest = json.loads((run / "training.json").read_text(encoding="utf8"))
    if (
        manifest["partitions"] != describe(parts)
        or manifest["config"] != cfg
        or manifest["data_sha256"] != stamp
    ):
        raise ValueError("Split or configuration disagrees with the training manifest")
    held = parts["test"]
    if max_tokens > model.bart.config.max_position_embeddings:
        raise ValueError("Generation limit exceeds model capacity")
    fresh(out)
    groups = [key(r.text) if cfg["split"] == "sentence" else r.subject for r in held]
    metrics, errors, predictions = {}, {}, {}
    refs = [r.text for r in held]
    for condition in CONDITIONS:
        hyps = generate(model, tok, held, batch, device, condition, cfg["seed"], max_tokens)
        predictions[condition] = hyps
        metrics[condition], errors[condition], counts = score(refs, hyps)
        print(
            f"{condition:10s} WER {metrics[condition]['wer']:.2%}  chrF {metrics[condition]['chrf']:.2f}",
            flush=True,
        )
    comparisons = {
        k: paired_gain(groups, errors[k], errors["signal"], counts, cfg["seed"])
        for k in CONDITIONS
        if k != "signal"
    }
    dataset = json.loads((data / "index.json").read_text(encoding="utf8"))["source"].get(
        "kind", "custom"
    )
    for condition, entry in comparisons.items():
        entry["changed_predictions"] = sum(
            a != b for a, b in zip(predictions["signal"], predictions[condition], strict=True)
        )
    result = {
        "dataset": dataset,
        "held_out": len(held),
        "reference_words": int(counts.sum()),
        "split": cfg["split"],
        "data_sha256": stamp,
        "epoch": state["epoch"],
        "training_condition": cfg["condition"],
        "max_tokens": max_tokens,
        "batch": batch,
        "device": device,
        "metrics": metrics,
        "comparisons": comparisons,
    }
    with (out / "predictions.jsonl").open("w", encoding="utf8") as f:
        for i, r in enumerate(held):
            f.write(
                json.dumps(
                    dict(
                        index=r.index,
                        subject=r.subject,
                        reference=r.text,
                        **{k: values[i] for k, values in predictions.items()},
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    save_json(out / "metrics.json", result)
    return result


def predict(run, path, device="cpu", max_tokens=64):
    if device == "cpu":
        torch.set_num_threads(1)
    model, tok, state = restore(run, device)
    x = validate(np.load(path, allow_pickle=False))
    if list(x.shape[1:]) != state["layout"]:
        raise ValueError(f"Need [words, channels, bins] with trailing dimensions {state['layout']}")
    limit = model.bart.config.max_position_embeddings
    if len(x) > limit or not 1 <= max_tokens <= limit:
        raise ValueError("Input or generation limit outside model capacity")
    eeg, mask = collate([x], device)
    return decode(model.generate(eeg, mask, max_tokens), tok)[0]
