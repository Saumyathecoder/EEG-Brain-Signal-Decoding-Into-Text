import unittest
from unittest.mock import patch

import numpy as np
import torch

from eegtext.batch import collate, labels, perturb
from eegtext.evaluate import edits, paired_gain, score
from eegtext.model import BrainTranslator, small_bart
from eegtext.records import Record


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.tok, bart = small_bart(["one", "one two three"] * 3)
        cls.model = BrainTranslator(3, bart)
        rng = np.random.default_rng(0)
        cls.trials = [rng.normal(size=(i, 3, 16)).astype("f") for i in (1, 4)]

    def test_padding_invariance(self):
        model = self.model.eval()
        a, b = self.trials
        eeg, mask = collate([a, b], "cpu")
        eeg[0, 1:] = 10000
        result = model.encode(eeg, mask)
        self.assertEqual(result.shape, (2, 4, 64))
        self.assertEqual(result[0, 1:].abs().max(), 0)
        solo = model.encode(*collate([a], "cpu"))
        torch.testing.assert_close(solo[0, 0], result[0, 0])
        alone = model.generate(*collate([a], "cpu"), 6)
        mixed = model.generate(eeg, mask, 6)
        torch.testing.assert_close(alone[0], mixed[0, : len(alone[0])])

    def test_no_teacher_forcing(self):
        with patch.object(self.model.bart, "generate", wraps=self.model.bart.generate) as spy:
            out = self.model.generate(*collate(self.trials, "cpu"), 5)
        self.assertEqual(out.shape[0], 2)
        self.assertEqual(spy.call_args.args, ())
        self.assertFalse({"input_ids", "labels", "decoder_input_ids"} & spy.call_args.kwargs.keys())
        self.assertIn("inputs_embeds", spy.call_args.kwargs)

    def test_gradients_and_padding(self):
        rows = [Record(i, None, s, "X", 1) for i, s in enumerate(["one", "one two three"])]
        target = labels(rows, self.tok, "cpu", 512)
        self.assertTrue((target[0] == -100).any())
        self.assertFalse((target == self.tok.pad_token_id).any())
        self.model.zero_grad()
        loss = self.model(*collate(self.trials, "cpu"), target)
        loss.backward()
        for param in (
            self.model.spatial_temporal[0].weight,
            self.model.sequence.weight_ih_l0_reverse,
        ):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            labels(rows, self.tok, "cpu", 1)

    def test_controls(self):
        x = self.trials[1]
        rng = perturb(x, "noise", 8, 3)
        np.testing.assert_array_equal(rng, perturb(x, "noise", 8, 3))
        self.assertFalse(np.array_equal(rng, perturb(x, "noise", 8, 4)))
        self.assertFalse(perturb(x, "zero", 8, 3).any())
        y = perturb(x, "shuffled", 8, 3)
        self.assertFalse(np.array_equal(x, y))
        np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(y, axis=0))


class Metrics(unittest.TestCase):
    def test_scores(self):
        self.assertEqual(edits("abc", "abd"), 1)
        self.assertEqual(edits("", "abcd"), 4)
        result, errors, counts = score(["One cat", "Two dogs"], ["one CAT", ""])
        self.assertEqual(result["wer"], 0.5)
        self.assertEqual(result["exact"], 0.5)
        self.assertEqual(result["empty_outputs"], 1)
        np.testing.assert_array_equal(counts, [2, 2])
        np.testing.assert_array_equal(errors, [0, 2])
        self.assertEqual(score(["hello"], [""])[0]["wer"], 1.0)
        self.assertGreater(score(["hello"], ["a b c"])[0]["wer"], 1.0)

    def test_paired_gain(self):
        n = np.array([1, 2, 3])
        result = paired_gain(["A", "A", "B"], n, n * 0, n, 4)
        self.assertEqual(result, {"gain_pp": 100, "units": 2, "ci95_pp": [100, 100]})
        self.assertIsNone(paired_gain(["A"] * 3, n, n, n, 4)["ci95_pp"])
