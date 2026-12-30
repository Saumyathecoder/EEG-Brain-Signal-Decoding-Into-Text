"""Train, test and inspect a fixation-aligned EEG-to-text model."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def parser():
    p = argparse.ArgumentParser(prog="python -m eegtext", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Read ZuCo results*.mat files or directories")
    prep.add_argument("inputs", type=Path, nargs="+")
    prep.add_argument("--channels", type=int, default=105)
    prep.add_argument("--bins", type=int, default=48)
    audit = commands.add_parser("inspect", help="Audit split overlap and the word-count cue")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--split", choices=["sentence", "reader"], default="sentence")
    audit.add_argument("--seed", type=int, default=42)
    fit = commands.add_parser("train", help="Fit and select a checkpoint by dev loss")
    fit.add_argument("--source", default="tiny", help="tiny, local BART directory, or Hub ID")
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--patience", type=int, default=3)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--split", choices=["sentence", "reader"], default="sentence")
    fit.add_argument("--condition", choices=["signal", "noise", "zero"], default="signal")
    fit.add_argument("--lr", type=float, default=0.002)
    fit.add_argument(
        "--bart-lr", type=float, help="0 freezes pretrained BART (default for pretrained)"
    )
    test = commands.add_parser(
        "evaluate", help="Generate on held-out data with three negative controls"
    )
    pred = commands.add_parser("predict", help="Decode one prepared .npy trial without a target")
    pred.add_argument("path", type=Path)
    demo = commands.add_parser(
        "demo", help="Train and evaluate a synthetic positive control offline"
    )
    report = commands.add_parser(
        "report", help="Render a private HTML report from evaluation files"
    )
    report.add_argument("folder", type=Path)
    for c in (fit, test):
        c.add_argument("--data", type=Path, required=True)
        c.add_argument("--batch", type=int, default=8)
    for c in (prep, fit, test, demo):
        c.add_argument("--out", type=Path, required=True)
    for c in (test, pred):
        c.add_argument("--run", type=Path, required=True)
        c.add_argument("--max-tokens", type=int, default=64)
    for c in (fit, test, pred):
        c.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    return p


def main(argv=None):
    p = parser()
    args = vars(p.parse_args(argv))
    cmd = args.pop("command")
    try:
        if cmd == "prepare":
            from .prepare import prepare

            paths = args.pop("inputs")
            prepare(paths, **args)
        elif cmd == "inspect":
            from .diagnostics import inspect_data

            print(json.dumps(inspect_data(**args), indent=2))
        elif cmd == "train":
            from .train import train

            train(**args)
        elif cmd == "predict":
            from .evaluate import predict

            print(predict(**args))
        elif cmd == "report":
            from .report import render

            render(**args)
        else:
            from .evaluate import evaluate
            from .report import render

            if cmd == "demo":
                from .demo import make_demo
                from .records import fresh
                from .train import train

                root = args["out"]
                fresh(root)
                data, run = root / "data", root / "model"
                make_demo(data)
                train(data, run, epochs=32, batch=16, lr=0.003, patience=8)
                args = {"data": data, "run": run, "out": root / "test", "max_tokens": 12}
            evaluate(**args)
            render(args["out"])
    except (ValueError, OSError, KeyError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
