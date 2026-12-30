"""Keep the training labels out of the signal-loading and prediction paths."""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

CONDITIONS = ("signal", "zero", "noise", "shuffled")


def perturb(x, condition, seed, index):
    """Use independent, order-invariant draws per recording."""
    rng = np.random.default_rng([seed, index])
    if condition == "signal":
        return x
    if condition == "zero":
        return np.zeros_like(x)
    if condition == "noise":
        return rng.standard_normal(x.shape, dtype=np.float32)
    if condition == "shuffled":
        order = rng.permutation(len(x))
        if len(x) > 1 and np.array_equal(order, np.arange(len(x))):
            order = np.roll(order, 1)
        return x[order]
    raise ValueError("Unknown signal condition")


def collate(arrays, device):
    lengths = torch.tensor([len(x) for x in arrays], device=device)
    eeg = pad_sequence([torch.from_numpy(x) for x in arrays], batch_first=True).to(device)
    mask = torch.arange(eeg.size(1), device=device)[None, :] < lengths[:, None]
    return eeg, mask


def signals(rows, device, condition, seed):
    return collate(
        [perturb(np.load(r.path, allow_pickle=False), condition, seed, r.index) for r in rows],
        device,
    )


def labels(rows, tok, device, limit):
    batch = tok(
        [r.text for r in rows], padding=True, return_tensors="pt", return_token_type_ids=False
    )
    if batch.input_ids.shape[1] > limit:
        raise ValueError(
            "A target exceeds the decoder position limit. Shorten the trial or change models."
        )
    return batch.input_ids.masked_fill(batch.attention_mask == 0, -100).to(device)


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def decode(ids, tok):
    return [
        s.strip()
        for s in tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    ]
