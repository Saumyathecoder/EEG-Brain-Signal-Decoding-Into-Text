"""Re-run paired pilot protocols on the two exact ZuCo source files."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from eegtext.diagnostics import inspect_data
from eegtext.evaluate import evaluate
from eegtext.prepare import prepare
from eegtext.records import digest, fresh, save_json
from eegtext.report import render
from eegtext.train import train

REFERENCE = Path(__file__).resolve().parent / "results"
BART_REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"


def sources(folder):
    manifest = json.loads((REFERENCE / "pilot.json").read_text())
    paths = []
    for entry in manifest["source"]["files"]:
        path = folder / entry["file"]
        if not path.is_file() or digest(path) != entry["sha256"]:
            raise ValueError(f"Missing or changed {path}. See docs/PILOT.md for the two downloads.")
        paths.append(path)
    return paths


def compare(name, result):
    published = json.loads((REFERENCE / name / "metrics.json").read_text())
    differences = {}
    for condition, scores in result["metrics"].items():
        baseline = published["metrics"][condition]
        differences[condition] = {
            metric: scores[metric] - baseline[metric]
            for metric in ("wer", "bleu", "chrf", "exact", "distinct_outputs")
        }
    return differences


def run(files, out, include_bart=False):
    paths = sources(files)
    fresh(out)
    data = out / "data"
    prepare(paths, data)
    info = inspect_data(data)
    save_json(out / "pilot.json", info)
    protocols = {"pilot": {}, "null": {"condition": "noise"}}
    if include_bart:
        from huggingface_hub import snapshot_download

        directory = snapshot_download(
            "facebook/bart-base",
            revision=BART_REVISION,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "merges.txt",
                "tokenizer.json",
                "vocab.json",
            ],
        )
        protocols["bart"] = {"source": directory, "lr": 0.001}
    for name, options in protocols.items():
        exp = out / name
        train(data, exp, epochs=2 if name == "bart" else 8, **options)
        result = evaluate(data, exp, exp / "test", max_tokens=48, batch=28 if name == "bart" else 8)
        render(exp / "test")
        differences = compare(name, result)
        save_json(exp / "deviations.json", differences)
        print(f"{name} deviations from reference: {differences}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("runs/reproduction"))
    parser.add_argument("--include-bart", action="store_true")
    run(**vars(parser.parse_args()))
