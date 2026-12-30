# EEG to text during reading

[![EEG decoding checks](https://github.com/Saumyathecoder/EEG-Brain-Signal-Decoding-Into-Text/actions/workflows/test.yml/badge.svg)](https://github.com/Saumyathecoder/EEG-Brain-Signal-Decoding-Into-Text/actions/workflows/test.yml)

**Can a decoder recover the sentence someone read from their EEG?** This project tests that question using word-aligned recordings from ZuCo. It compares generated text with predictions made after replacing the same recording with zeros, noise or shuffled windows.

The pipeline works offline on recordings that already have eye-tracking alignment. It requires a complete sentence recording. The experiment does **not** demonstrate live transcription, imagined speech or a clinical communication interface.

[Quick start](#quick-start) · [Real-data pilot](#real-data-pilot) · [Protocol and downloads](docs/PILOT.md) · [Origins](#origins-and-references)

## Real-data pilot

**Neither model reliably recovered the sentences in this pilot.** Two public recordings yielded 550 usable trials. Grouping repeated text across both readers left 56 test trials covering 50 sentences. Each model generated its own tokens without seeing the reference during decoding.

| Model | EEG WER | Noise WER | Unique EEG outputs | Exact matches |
| --- | ---: | ---: | ---: | ---: |
| [Compact BART trained on EEG](results/pilot/metrics.json) | 99.08% | 99.08% | 1 | 0/56 |
| [Compact BART trained on noise](results/null/metrics.json) | 99.08% | 99.08% | 1 | 0/56 |
| [Frozen pretrained BART with a trained EEG encoder](results/bart/metrics.json) | 191.35% | 192.61% | 12 | 0/56 |

Lower word error rate (WER) is better. Extra generated words count as insertions, so WER can exceed 100%. The compact decoder repeated a single output. Pretrained BART changed 50 of 56 predictions when given noise, yet its advantage over noise was only 1.26 percentage points. The paired interval includes zero.

![Paired word error differences for frozen BART. All three 95% intervals include zero.](docs/controls.svg)

**Why preserve the number of windows?** A linear model using only the usable word count estimated test sentence length with a mean absolute error of 2.47 words. Guessing the median training length missed by 8.34 words. Every control keeps this cue available. [Inspect the split and length audit](results/pilot.json).

These are single-seed findings for two readers who also occur in training. Different optimization budgets, tokenizers and language priors limit comparisons across models. See [methods, caveats and exact input hashes](docs/PILOT.md).

## Quick start

Use Python 3.12. The commands below target Linux with a CPU.

```bash
git clone https://github.com/Saumyathecoder/EEG-Brain-Signal-Decoding-Into-Text.git
cd EEG-Brain-Signal-Decoding-Into-Text
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m eegtext demo --out runs/demo
```

Open `runs/demo/test/report.html` to compare each generated sentence with its controls. Everything in this demo runs locally after installation. The demo creates random word templates and adds noise. The reference run recovered [18 of 18 trials](results/demo/metrics.json) spanning six unseen word combinations. This is a **software check using artificial signals**.

To decode one prepared trial, supply only its array and the saved model.

```bash
python -m eegtext predict --run runs/demo/model runs/demo/data/0000020.npy --max-tokens 12
```

## Work with ZuCo

Get the [two reference files](docs/PILOT.md#inputs) or place your own ZuCo MATLAB results under `dataset/`. The importer supports classic MAT files and HDF5-based MATLAB v7.3 files. Each training or evaluation run needs a new or empty output directory.

```bash
python -m eegtext prepare dataset --out data/zuco
python -m eegtext inspect --data data/zuco
python -m eegtext train --data data/zuco --out runs/compact --epochs 8
python -m eegtext evaluate --data data/zuco --run runs/compact --out runs/compact/test --max-tokens 48
```

For the paired experiment use `python reproduce.py`. Add `--include-bart` for the frozen pretrained model. See the [pilot instructions](docs/PILOT.md#run) for requirements.

| Goal | Option or command |
| --- | --- |
| Evaluate on previously unseen readers | Pass `--split reader` to inspect and train. Requires at least three readers. Sentences may recur across readers. |
| Train a control with identical length information | Use `--condition noise` or `--condition zero` with the same seed. |
| Initialize a pretrained model | Use `--source facebook/bart-base` or a local BART directory with safetensors. The default freezes pretrained BART. Set a positive `--bart-lr` to fine-tune it. |
| Use a compatible GPU installation | Pass `--device cuda:0` to train, evaluate or predict. The published runs used CPU. |
| Rebuild the local report | `python -m eegtext report runs/compact/test` |
| Run the test suite | `python -m unittest discover -s tests -v` |

## What happens to one trial?

1. The loader selects the first valid EEG fixation for each available word in reading order. It centers, resamples and scales each window. The default output has shape **words × 105 channels × 48 time bins**.
2. Convolutions mix channels and extract temporal features. A bidirectional LSTM combines the valid windows, skipping padding. BART receives their projected embeddings and a mask.
3. During training the decoder sees the preceding target tokens. Validation loss selects the checkpoint. At test time greedy generation starts without any reference text.
4. The evaluator scores every trial with WER, exact match, BLEU and chrF. It reports changed and distinct predictions, empty outputs and paired uncertainty intervals. The HTML report highlights constant predictions and insensitivity to noise.

Keep `best.pt`, `tokenizer/`, `history.json` and `training.json` together. Evaluation verifies the input hashes and split membership. Local arrays, predictions, trial reports and model checkpoints are ignored under the recommended paths. Reports contain stimulus text and reader identifiers. Review them before sharing.

## Origins and references

Maintained by [Saumya Joshi](https://github.com/Saumyathecoder). The [original snapshot](https://github.com/Saumyathecoder/EEG-Brain-Signal-Decoding-Into-Text/tree/32f6d30fb8f28c62f695b3bd27ec1d77e185ca9a) contained training, model, data and evaluation files identical to [Hamza Amrani and collaborators' EEG-to-Text implementation](https://github.com/hamzaamrani/EEG-to-Text-Decoding/tree/0b8cf03b040e37f9e573fced95ad47667b194557). The current implementation replaces that code with the pipeline and diagnostics described above. The old script names forward to the new commands. Regenerate arrays from MATLAB and retrain because the old pickles, flags and checkpoints use different formats.

- Hollenstein et al. [ZuCo 1.0](https://doi.org/10.1038/sdata.2018.291) and [ZuCo 2.0](https://aclanthology.org/2020.lrec-1.18/) describe the reading datasets.
- [Are EEG-to-Text Models Working?](https://arxiv.org/abs/2405.06459) motivates reference-free generation and noise controls.
- Lewis et al. [BART](https://aclanthology.org/2020.acl-main.703/) describes the underlying sequence-to-sequence model.
