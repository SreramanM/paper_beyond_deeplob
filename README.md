# Beyond DeepLOB: Final Paper Codes

Final code for **"Beyond DeepLOB: Novel Deep Learning Architectures for Mid-Price Prediction of Limit Order Book"** by Sreraman Muralidharan.

## Models

| Paper model | File |
|---|---|
| DeepLOB baseline, adapted to 144 features and 32 convolutional filters | `deeplob.py` |
| PVSLOB: raw price, raw volume, and derived streams with separate Bilinear Normalization (BiN), concatenation, and alternating temporal/feature Transformer layers | `pvslob.py` |
| PVSLOB (cross-attention): per-stream BiN, bidirectional price-volume cross-attention, additive derived-stream fusion, Transformer trunk, and EMA | `pvslob_cross_attention.py` |
| VGLOB: DeepLOB backbone with FiLM conditioning on window-mean level-1 spread and order-book imbalance | `vglob.py` |
| SAL: DeepLOB backbone with two sparse self-attention layers before the LSTM | `sal.py` |

The executable model code is preserved from the final paper runs. File names have been cleaned for release; some internal historical class names and comments remain in the source.

## Data

The experiments use the public FI-2010 NoAuction benchmark release. The dataset is not redistributed here.

Place `BenchmarkDatasets.zip` in this directory, or pass its location through `DATA`. The codes expect the archive to contain the original `BenchmarkDatasets/NoAuction/...` directory structure. VGLOB reads both the ZScore features and the aligned DecPre files used for its conditioning variables.

## Final protocol

- Input: 100 consecutive FI-2010 representations, 144 features.
- Development file: cumulative CF_7, days 1-7.
- Split: first 80% of CF_7 samples for training; remaining samples for validation after an embargo of 100 samples, or 99 samples for the two PVSLOB configurations.
- Test: days 8, 9, and 10, windowed separately by day, giving 139,290 test windows.
- Horizons: `k = 10, 50, 100`, corresponding to label indices `0, 3, 4`.
- Seeds: `42, 1, 2`.
- Checkpoint: highest validation Macro-F1.
- SAL paper runs use `--top-k 20`. This is set explicitly by the runner because the standalone `sal.py` default is 10.

Model-specific optimizers, learning rates, batch sizes, schedules, and stopping rules are the defaults in the individual files and are recorded in every output JSON.

## Installation

```bash
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA version if the default package does not match your system. `torch-ema` is required for the PVSLOB cross-attention paper configuration.

## Run all 45 paper experiments

```bash
DATA=/path/to/BenchmarkDatasets.zip GPU=0 bash run_paper_experiments.sh
```

The matrix is:

```text
5 model configurations x 3 horizons x 3 seeds = 45 runs
```

Completed JSON files are skipped, so an interrupted matrix can be resumed with the same command. Results are written to `results/` by default.

## Run one model

Example: PVSLOB at `k=100`, seed 42:

```bash
python pvslob.py   --data /path/to/BenchmarkDatasets.zip   --k-index 4   --seed 42   --out results/pvslob_k100_seed42.json
```

Label-index mapping:

| `--k-index` | Horizon |
|---:|---:|
| 0 | 10 |
| 1 | 20 |
| 2 | 30 |
| 3 | 50 |
| 4 | 100 |

Only indices 0, 3, and 4 are used in the paper.

## Outputs

Each JSON records the model, horizon, seed, hyperparameters, parameter count, best epoch, validation Macro-F1, training history, test accuracy, test Macro-F1, per-class classification report, and confusion matrix. The scripts may also save diagnostic plots beside the JSON outputs.
