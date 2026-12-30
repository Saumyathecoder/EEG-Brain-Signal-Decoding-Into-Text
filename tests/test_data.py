import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.io import savemat

from eegtext.prepare import prepare, transform
from eegtext.records import (
    Record,
    key,
    partition,
    read_records,
    validate,
    write_records,
)


class RawDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.arange(40).reshape(2, 20).astype(np.float32)

    def test_both_matlab_readers(self):
        classic = self.root / "resultsZAB_NR.mat"
        newer = self.root / "resultsYAC_NR.mat"
        text = "Read café"
        cells = np.empty(2, dtype=object)
        cells[0] = self.x
        cells[1] = self.x + 1
        words = np.array(
            [{"rawEEG": self.x}, {"rawEEG": cells}, {"rawEEG": np.empty(0)}], dtype=object
        )
        savemat(classic, {"sentenceData": {"content": text, "word": words}})
        with h5py.File(newer, "w") as file:

            def refs(parent, name, items):
                return parent.create_dataset(
                    name, data=np.array([[item.ref] for item in items], dtype=h5py.ref_dtype)
                )

            d = file.create_group("sentenceData")
            chars = file.create_dataset("text", data=np.array([[ord(c)] for c in text], "uint16"))
            refs(d, "content", [chars])
            block = file.create_group("words")
            refs(d, "word", [block])
            segment = file.create_dataset("example", data=self.x.T)
            missing = file.create_dataset("empty", data=[0, 0])
            missing.attrs["MATLAB_empty"] = 1
            refs(
                block,
                "rawEEG",
                [refs(file, "one", [segment]), refs(file, "two", [segment, segment]), missing],
            )
        target = self.root / "out"
        prepare([self.root], target, 2, 16)
        records, layout, _ = read_records(target)
        self.assertEqual(layout, [2, 16])
        self.assertEqual([r.text for r in records], [text, text])
        self.assertEqual([r.words for r in records], [2, 2])
        self.assertEqual([r.subject for r in records], ["YAC", "ZAB"])
        np.testing.assert_array_equal(np.load(records[0].path), np.load(records[1].path))
        files = json.loads((target / "index.json").read_text())["source"]["files"]
        self.assertEqual([f["missing_or_bad_words"] for f in files], [1, 1])

    def test_degenerate_windows(self):
        for a in [np.ones((2, 10)), self.x * np.nan, np.ones(8), self.x[:, :3]]:
            self.assertIsNone(transform(a, 2, 8))
        with self.assertRaisesRegex(ValueError, "channels"):
            transform(self.x, 3, 8)
        result = transform(self.x, 2, 12)
        self.assertAlmostEqual(float(np.mean(result**2)), 1, places=5)
        np.testing.assert_allclose(transform(self.x * 4 + 8, 2, 12), result, atol=1e-6)
        for bad in [self.x, np.empty((0, 2, 10)), np.full((1, 3, 10), np.inf)]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_integrity_and_no_overwrite(self):
        out = self.root / "data"
        records = [("a", "R", self.x[None])]
        write_records(out, records, {"kind": "test"})
        with self.assertRaises(ValueError):
            write_records(out, records, {})
        np.save(out / "0000000.npy", self.x[None] * 2)
        with self.assertRaisesRegex(ValueError, "Changed"):
            read_records(out)

    def test_splits(self):
        rows = [
            Record(i, self.root, t, reader, 1)
            for i, (t, reader) in enumerate(
                (t, r) for t in ("A b", " a   B ", "C", "D", "E", "F") for r in ("a", "b", "c", "d")
            )
        ]
        for mode in ["reader", "sentence"]:
            parts = partition(rows, mode, 87)
            self.assertEqual(parts, partition(list(rows), mode, 87))
            self.assertEqual(len(rows), sum(map(len, parts.values())))
            seen = set()
            for items in parts.values():
                groups = {r.subject if mode == "reader" else key(r.text) for r in items}
                self.assertTrue(groups)
                self.assertFalse(seen & groups)
                seen.update(groups)
        with self.assertRaises(ValueError):
            partition(rows[:3], "sentence", 42)
