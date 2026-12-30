# Reproducing the two-reader pilot

The pilot checks the data and evaluation pipeline on a deliberately small public subset. It cannot establish population-level decoding performance. Reader identity is confounded with corpus version, and both readers appear in every split.

## Inputs

Download the normal-reading MATLAB results files into `dataset/` under the repository root. Use the filenames below. Allow about 2 GB for these downloads, plus space for processing and checkpoints.

| File | Public data | SHA-256 |
| --- | --- | --- |
| [resultsZAB_NR.mat](https://osf.io/download/uzve3/) | [ZuCo 1.0](https://osf.io/q3zws/) · task 2 | `e1c8d551319fdd31de1b874551dfb0b0898f3b461e2e1a4a2ec327fe7829ef8c` |
| [resultsYAC_NR.mat](https://osf.io/download/6g23c/) | [ZuCo 2.0](https://osf.io/2urht/) · task 1 | `0fbe472ed81fd80697c051e89d2af72ec12ebd2b4ec25f65ce47460aec26d8f5` |

For this run the files were obtained from the [ZuCo 1.0 mirror](https://huggingface.co/datasets/lemon2004/Zuco1.0) and [ZuCo 2.0 mirror](https://huggingface.co/datasets/lemon2004/Zuco2.0). Both file hashes matched the original OSF records. Please credit the corpus authors and check the data terms before sharing material. This repository publishes aggregate results only.

## Run

After the [installation steps](../README.md#quick-start), run one of these commands from the project root.

```bash
# Both small models, entirely offline once the two files are present
python reproduce.py --files dataset --out runs/reproduction

# Both small models and a frozen pretrained model, with an initial model download
python reproduce.py --files dataset --include-bart --out runs/full
```

The script verifies both checksums before preparing the data. Each model directory contains a local HTML report under `test/`, plus `deviations.json` with signed differences from the committed metrics. Re-run into a fresh directory. Exact scores can vary with PyTorch, CPU, library versions and device. Source hashes are stable. Prepared-array hashes can vary across numerical environments.

Reference fits used Python 3.12.16, PyTorch 2.6.0+cpu, a single CPU thread, the versions in [requirements.txt](../requirements.txt), seed 42 and batch size 8. The frozen model uses [facebook/bart-base at this revision](https://huggingface.co/facebook/bart-base/tree/aadd2ab0ae0c8268c7c9693540e9904811f36177). Its weights and tokenizer were loaded locally from the same revision for the pilot. Use the pretrained model under its own terms.

| Protocol | Fitting inputs | Epoch limit | EEG learning rate | BART learning rate | Evaluation batch |
| --- | --- | ---: | ---: | ---: | ---: |
| [Compact](../results/pilot/) | EEG | 8 | 0.002 | 0.002 | 8 |
| [Noise control](../results/null/) | Fixed Gaussian noise | 8 | 0.002 | 0.002 | 8 |
| [Pretrained](../results/bart/) | EEG | 2 | 0.001 | Frozen | 28 |

All models use the same examples in the same partitions. Every evaluation uses greedy decoding with a 48-token cap, independent of the reference. The small and pretrained tokenizers segment text differently. The cap can cut long generations short. Loss values are comparable across epochs within a run. Different vocabularies, model sizes and optimization budgets limit direct comparisons between architectures.

## Data and model

1. Read classic MATLAB structures with SciPy or follow HDF5 references with h5py. For each word, use the first valid fixation in the supplied reading alignment. Skip absent, nonfinite, flat or very short windows. Require a consistent channel layout. Keep the full sentence target even when some words have no fixation.
2. Remove each channel's temporal mean, resample each window to 48 relative time bins by Fourier resampling, scale by its overall RMS and clip to ±8. This discards explicit fixation duration and assumes periodic boundaries for resampling. Ocular and muscular artifacts may remain. The project relies on the corpus alignment and preprocessing.
3. Store one float32 array per sentence with dimensions **usable words × 105 channels × 48 bins**. The pilot retained all 300 ZAB sentences and 250 of 349 YAC entries. The other 99 YAC entries had no usable word structure. See [the import and split audit](../results/pilot.json).
4. Normalize text with Unicode NFKC, case folding and whitespace collapse. Shuffle the sorted unique keys with a seeded generator. Reserve 10% of keys each for test and validation, rounded and with a minimum of one group. The 550 records represent 496 sentence keys. The 438 training, 56 development and 56 test recordings share no normalized texts between partitions. Near-duplicates with different punctuation may remain.
5. A spatial convolution mixes channels. A temporal convolution and pooling encode each window. A packed bidirectional LSTM processes only the valid word sequence. Its projected states enter BART through the encoder embeddings. The model receives neither reader IDs nor word identities as input. The compact byte-level BPE vocabulary is learned on training sentences only.
6. Fit with AdamW, clip the gradient norm at 1 and ignore padded target positions. Select the checkpoint with minimum token-weighted validation negative log likelihood. Stop after three unimproved epochs. During evaluation, BART generates from the EEG embeddings and padding mask alone.

## What the controls measure

- **Zero** retains window counts and positions. The language model can exploit both.
- **Noise** replaces each valid window with independent standard normal values. Each example has a deterministic draw. The separately trained noise model uses noise for fitting and checkpoint selection, too.
- **Shuffled** permutes windows within a recording, preserving their values and count. Single-window items cannot change order. All conditions share the same test records.
- **Length diagnostic** regresses reference word count on usable window count with an intercept, using training data only. Predictions have a minimum of one word. Compare test mean absolute error with the constant training median. Window count alone reduces this error from 8.34 to 2.47 words.

Word error rate (WER) sums word-level edit distances and divides by total reference words. It can exceed 100% through insertions. Exact match and WER use the same text normalization as splitting and retain punctuation. BLEU and chrF use SacreBLEU on the original strings. Signatures are in the metrics files.

For each control the reported gain is **control WER minus signal WER** in percentage points. The 95% percentile intervals use 2,000 paired bootstrap draws of complete held-out sentence groups, recomputing the ratio for each draw. Reader-split runs resample readers and omit intervals with only one test reader. These intervals condition on fitted models and the particular controls. They omit optimization variability and cannot account for reader dependence in this two-reader pilot.

A changed prediction establishes sensitivity. Accuracy requires a separate comparison with the reference. Language priors, eye movements, timing, residual artifacts and possible overlap with pretraining text all limit interpretation. A stronger follow-up would include several seeds, a larger cohort and simultaneous reader and text holdouts.
