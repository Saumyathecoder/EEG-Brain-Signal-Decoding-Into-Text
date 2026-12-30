import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eegtext.diagnostics import inspect_data, length_check
from eegtext.evaluate import evaluate, predict
from eegtext.records import Record, write_records
from eegtext.report import render
from eegtext.train import train


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "records"
        self.run = self.root / "model"
        rng = np.random.default_rng(142)
        write_records(
            self.data,
            (
                (f"sample {i}", "<script>x</script>", rng.normal(size=(1 + i % 4, 3, 8)))
                for i in range(16)
            ),
            {"kind": "test"},
        )

    def test_full_cycle(self):
        summary = inspect_data(self.data)
        self.assertEqual(summary["partitions"]["test"]["shared_sentences_with_train"], 0)
        history = train(self.data, self.run, epochs=2, batch=5)
        test = self.root / "test"
        metrics = evaluate(self.data, self.run, test, batch=2, max_tokens=6)
        self.assertEqual(metrics["epoch"], min(history, key=lambda x: x["dev_nll"])["epoch"])
        self.assertEqual(metrics["held_out"], 2)
        render(test)
        html = (test / "report.html").read_text(encoding="utf8")
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        preds = [json.loads(line) for line in (test / "predictions.jsonl").read_text().splitlines()]
        for row in preds:
            path = self.data / f"{row['index']:07d}.npy"
            self.assertEqual(predict(self.run, path, max_tokens=6), row["signal"])
        self.assertEqual(history, train(self.data, self.root / "repeat", epochs=2, batch=5))
        with self.assertRaisesRegex(ValueError, "populated"):
            evaluate(self.data, self.run, test)
        conflict = self.run / "training.json"
        manifest = json.loads(conflict.read_text())
        manifest["partitions"]["test"]["indices"] = []
        conflict.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest"):
            evaluate(self.data, self.run, self.root / "bad")
        np.save(self.root / "bad.npy", np.ones((2, 4, 8)))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            predict(self.run, self.root / "bad.npy")

    def test_length_baseline(self):
        rows = [Record(i, None, "test " * (i + 1), "R", i + 1) for i in range(10)]
        result = length_check({"train": rows[:7], "test": rows[7:]})
        self.assertAlmostEqual(result["length_only_mae"], 0)
        self.assertGreater(result["constant_mae"], 1)
        self.assertAlmostEqual(result["train_median_words"], 4)

    def test_bad_hyperparameters(self):
        for opts in ({"epochs": 0}, {"seed": -1}, {"lr": float("nan")}, {"bart_lr": 0}):
            with self.assertRaises(ValueError):
                train(self.data, self.run, **opts)
