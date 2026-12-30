"""Positive control with known compositional structure. No participant data."""

from itertools import product

import numpy as np

from .records import write_records


def make_demo(out):
    rng = np.random.default_rng(817)
    slots = [
        ("red", "blue", "green", "gold"),
        ("birds", "cats", "dogs", "fish"),
        ("wait", "play", "rest", "hide"),
    ]
    templates = {
        word: rng.normal(size=(8, 24)).astype(np.float32) for slot in slots for word in slot
    }

    def samples():
        for reader in range(3):
            for words in product(*slots):
                x = np.stack([templates[w] for w in words])
                yield (
                    " ".join(words),
                    f"demo{reader}",
                    x + rng.normal(0, 0.15, x.shape).astype(np.float32),
                )

    write_records(out, samples(), {"kind": "synthetic", "seed": 817})
