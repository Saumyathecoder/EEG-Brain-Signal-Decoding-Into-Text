"""Import ZuCo normal-reading MATLAB records without building an intermediate pickle."""

import re
from collections import Counter

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample

from .records import digest, write_records


def classic(path):
    sentences = loadmat(
        path, variable_names=["sentenceData"], struct_as_record=False, squeeze_me=True
    )["sentenceData"]
    for sentence in np.atleast_1d(sentences):
        words = []
        for word in np.atleast_1d(getattr(sentence, "word", [])):
            raw = np.asarray(getattr(word, "rawEEG", []))
            cells = raw.ravel() if raw.dtype.hasobject else [raw]
            words.append([np.asarray(c) for c in cells])
        text = getattr(sentence, "content", "")
        yield text if isinstance(text, str) else "", words


def dereference(file, field):
    if not isinstance(field, h5py.Dataset) or field.attrs.get("MATLAB_empty", 0):
        return []
    if h5py.check_dtype(ref=field.dtype) is None:
        return [field]
    return [file[ref] if ref else None for ref in field[()].ravel()]


def hdf(path):
    with h5py.File(path, "r") as file:
        sentences = file["sentenceData"]
        texts = dereference(file, sentences["content"])
        blocks = dereference(file, sentences["word"])
        for chars, block in zip(texts, blocks, strict=True):
            words = []
            text = ""
            if chars is not None and not chars.attrs.get("MATLAB_empty", 0):
                text = (
                    np.asarray(chars[()], dtype="<u2").tobytes().decode("utf-16-le").strip("\x00")
                )
            if isinstance(block, h5py.Group) and "rawEEG" in block:
                for cell in dereference(file, block["rawEEG"]):
                    words.append(
                        [
                            fix[()].T
                            for fix in dereference(file, cell)
                            if fix is not None and not fix.attrs.get("MATLAB_empty", 0)
                        ]
                    )
            yield text, words


def transform(raw, channels, bins):
    """Convert channels × samples to a common time grid within each fixation."""
    if raw.ndim != 2 or raw.shape[1] < 4 or not raw.size:
        return None
    if raw.shape[0] != channels:
        raise ValueError(f"Found {raw.shape[0]} channels, expected {channels}. Check the montage.")
    if not np.isfinite(raw).all():
        return None
    x = raw.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    x = resample(x, bins, axis=1)
    rms = np.sqrt(np.mean(x * x))
    if rms < 1e-10:
        return None
    return np.clip(x / rms, -8, 8).astype(np.float32)


def prepare(paths, out, channels=105, bins=48):
    if bins < 8 or channels < 1:
        raise ValueError("Use at least one channel and eight time bins")
    files = sorted(f for p in paths for f in (p.rglob("results*.mat") if p.is_dir() else [p]))
    if not files:
        raise ValueError("No results*.mat files found")
    source = {"kind": "ZuCo", "bins": bins, "channels": channels, "files": []}
    seen = set()

    def samples():
        for path in files:
            match = re.fullmatch(r"results([A-Za-z0-9]+)_.+\.mat", path.name)
            if not match:
                raise ValueError("Expected a ZuCo file like resultsZAB_NR.mat")
            sha = digest(path)
            if sha in seen:
                raise ValueError("Duplicate input file")
            seen.add(sha)
            counts = Counter()
            loader = hdf if h5py.is_hdf5(path) else classic
            for text, words in loader(path):
                counts["sentences"] += 1
                accepted = []
                for cells in words:
                    counts["words"] += 1
                    for fix in cells:
                        x = transform(fix, channels, bins)
                        if x is not None:
                            accepted.append(x)
                            break
                    else:
                        counts["missing_or_bad_words"] += 1
                if text.strip() and accepted:
                    counts["accepted"] += 1
                    yield " ".join(text.split()), match[1], np.stack(accepted)
            if not counts["accepted"]:
                raise ValueError(f"No usable sentences in {path.name}. Check rawEEG.")
            print(path.name, dict(counts), flush=True)
            source["files"].append(
                {"file": path.name, "sha256": sha, "format": loader.__name__, **counts}
            )

    write_records(out, samples(), source)
