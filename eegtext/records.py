"""A small index and one memory-mappable, non-pickle array per sentence."""

import hashlib
import json
import random
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8"
    )


def fresh(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Choose a new output directory. Already populated: {path}")


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate(x):
    if x.ndim != 3 or min(x.shape) < 1 or x.shape[-1] < 8:
        raise ValueError("Expected [words, channels, samples] with at least 8 samples per word")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("EEG must be a finite real array")
    if np.max(np.abs(x.astype(np.float64, copy=False))) > np.finfo(np.float32).max:
        raise ValueError("EEG values exceed float32 range")
    return x.astype(np.float32, copy=False)


def write_records(out, samples, provenance):
    fresh(out)
    rows = []
    shape = None
    for text, subject, signal in samples:
        if not key(text) or not subject.strip():
            raise ValueError("Every training example needs text and a reader ID")
        x = validate(signal)
        if shape is not None and x.shape[1:] != shape:
            raise ValueError("All records must share the same channel and sample layout")
        shape = x.shape[1:]
        path = out / f"{len(rows):07d}.npy"
        np.save(path, x, allow_pickle=False)
        rows.append({"text": text, "subject": subject, "words": len(x), "sha256": digest(path)})
    if not rows:
        raise ValueError("No valid EEG records found. Check sentenceData and rawEEG fields.")
    save_json(
        out / "index.json", {"version": 1, "layout": shape, "source": provenance, "records": rows}
    )
    print(f"Prepared {len(rows)} recordings in {out}")


@dataclass(frozen=True)
class Record:
    index: int
    path: Path
    text: str
    subject: str
    words: int


def read_records(root):
    path = root / "index.json"
    data = json.loads(path.read_text(encoding="utf8"))
    if data["version"] != 1 or not data["records"]:
        raise ValueError("Invalid index")
    records = []
    for i, item in enumerate(data["records"]):
        file = root / f"{i:07d}.npy"
        if digest(file) != item["sha256"]:
            raise ValueError(f"Changed EEG record {i}")
        x = validate(np.load(file, allow_pickle=False))
        if list(x.shape) != [item["words"], *data["layout"]]:
            raise ValueError(f"Unexpected dimensions in record {i}")
        if not key(item["text"]) or not item["subject"].strip():
            raise ValueError(f"Missing label or reader in record {i}")
        records.append(Record(i, file, item["text"], item["subject"], len(x)))
    return records, data["layout"], digest(path)


def partition(records, mode, seed):
    if mode not in ("sentence", "reader"):
        raise ValueError("Unknown partition scheme")
    groups = [key(r.text) if mode == "sentence" else r.subject for r in records]
    unique = sorted(set(groups))
    if len(unique) < 3:
        raise ValueError(f"At least 3 distinct {mode} groups are required")
    random.Random(seed).shuffle(unique)
    n = max(1, round(0.1 * len(unique)))
    test, dev = set(unique[:n]), set(unique[n : 2 * n])
    parts = {"train": [], "dev": [], "test": []}
    for record, group in zip(records, groups, strict=True):
        parts["test" if group in test else "dev" if group in dev else "train"].append(record)
    return parts


def describe(parts):
    train = parts["train"]
    sentences = {key(r.text) for r in train}
    readers = {r.subject for r in train}
    result = {}
    for name, rows in parts.items():
        texts = {key(r.text) for r in rows}
        people = Counter(r.subject for r in rows)
        result[name] = {
            "indices": [r.index for r in rows],
            "count": len(rows),
            "sentences": len(texts),
            "readers": dict(people),
            "shared_sentences_with_train": len(sentences & texts),
            "shared_readers_with_train": len(readers & set(people)),
        }
    return result
