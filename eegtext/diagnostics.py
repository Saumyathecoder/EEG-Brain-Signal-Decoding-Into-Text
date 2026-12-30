"""Measure a segmentation cue available to every model, including the noise controls."""

import json

import numpy as np

from .records import describe, partition, read_records


def length_check(parts):
    """Fit only on the training split. Never inspect voltage values."""

    def arrays(rows):
        x = np.array([[1.0, r.words] for r in rows])
        y = np.array([len(r.text.split()) for r in rows])
        return x, y

    train, target = arrays(parts["train"])
    test, truth = arrays(parts["test"])
    intercept, slope = np.linalg.lstsq(train, target, rcond=None)[0]
    estimated = np.maximum(1, test @ np.array([intercept, slope]))
    return {
        "train_median_words": float(np.median(target)),
        "intercept": float(intercept),
        "slope": float(slope),
        "constant_mae": float(np.mean(np.abs(truth - np.median(target)))),
        "length_only_mae": float(np.mean(np.abs(truth - estimated))),
    }


def inspect_data(data, split="sentence", seed=42):
    rows, layout, stamp = read_records(data)
    parts = partition(rows, split, seed)
    summary = describe(parts)
    for row in summary.values():
        row.pop("indices")
    source = json.loads((data / "index.json").read_text(encoding="utf8"))["source"]
    return {
        "data_sha256": stamp,
        "source": source,
        "layout": layout,
        "split": split,
        "seed": seed,
        "partitions": summary,
        "length_diagnostic": length_check(parts),
    }
