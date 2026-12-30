"""The public tables must agree with one another and the generated figure."""

import json
import unittest
from pathlib import Path

from scripts.plot_controls import chart

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / "results" / path).read_text())


class PublishedPilot(unittest.TestCase):
    def test_pilot_records(self):
        audit = read("pilot.json")
        parts = audit["partitions"]
        self.assertEqual(
            sum(p["count"] for p in parts.values()),
            sum(f["accepted"] for f in audit["source"]["files"]),
        )
        self.assertEqual(sum(p["sentences"] for p in parts.values()), 496)
        for name in ("dev", "test"):
            self.assertEqual(parts[name]["shared_sentences_with_train"], 0)
        for name in ("pilot", "null", "bart", "demo"):
            result = read(name + "/metrics.json")
            history = read(name + "/history.json")
            best = min(history["history"], key=lambda x: x["dev_nll"])
            self.assertEqual(result["epoch"], best["epoch"])
            self.assertEqual(result["epoch"], history["best_epoch"])
            if name != "demo":
                self.assertEqual(result["data_sha256"], audit["data_sha256"])
                self.assertEqual(result["held_out"], parts["test"]["count"])
                self.assertEqual(result["reference_words"], 1191)
            for condition, comparison in result["comparisons"].items():
                m = result["metrics"]
                expected = 100 * (m[condition]["wer"] - m["signal"]["wer"])
                self.assertAlmostEqual(comparison["gain_pp"], expected)
                self.assertLessEqual(comparison["changed_predictions"], result["held_out"])
                self.assertEqual(
                    comparison["units"], 6 if name == "demo" else parts["test"]["sentences"]
                )

    def test_chart(self):
        svg = chart(read("bart/metrics.json"))
        self.assertEqual(svg, (ROOT / "docs/controls.svg").read_text(encoding="utf8"))
