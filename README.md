# Lightweight Learned Image Compression for Laptop-Class Training

DIP Project A.1, Milestone 2. Ahmed Khalifa and Moatsm Eldeeb.

We train `ScaleHyperprior` (Ballé et al. 2018) at widths W32, W64 and W128 and λ ∈ {0.0018,
0.0035, 0.0067, 0.0130}, all on a Kaggle T4. We compare them on Kodak against JPEG 4:2:0 and
CompressAI's pretrained `bmshj2018-hyperprior` models.

## Files

| File | Owner | What it does |
|---|---|---|
| `common.py` | both | Paths, constants, `load_model()`, checkpoint keys, CSV columns |
| `prepare_data.py` | Ahmed | DIV2K memmap and the 512×512 validation crops |
| `train.py` | Ahmed | Training, B/T checkpoints, resume, timing mode |
| `evaluate.py` | Moatsm | JPEG and learned codecs → per-image CSVs |
| `bdrate.py` | Moatsm | BD-rate tables |
| `plots.py` | Moatsm | RD curves |
| `report_results.py` | Ahmed | Training summary, complexity, CPU timing, reference checks, qualitative crops, training curves |
| `refs/` | Ahmed | Four Kodak reference curves copied from CompressAI's `results/image/kodak` (its license in `refs/LICENSE`), read by `report_results.py --refs refs` |

Each file's docstring has its spec. Every script also works as an import:

| Function | File |
|---|---|
| `prepare_train(src)`, `prepare_val(src)` | `prepare_data.py` |
| `train(width, lmbda, B, T_hours, phase, resume, stop_after_hours, gpu)` | `train.py` |
| `train_parallel(width, lmbdas, gpus, B, T_hours, ...)`: one λ per GPU | `train.py` |
| `time_throughput(width, lmbda, minutes, gpu)` → it/s | `train.py` |
| `time_throughput_parallel(width, gpus, lmbda, minutes)` → it/s per GPU | `train.py` |
| `budget(H_hours, r_128, gpus, overhead_hours)` → (T_hours, B) | `train.py` |
| `evaluate(models, dataset)` → rows | `evaluate.py` |
| `bd_rate(...)`, `bd_tables(dataset)` → rows | `bdrate.py` |
| `plot_rd(dataset)` → PDF paths | `plots.py` |
| `load_model(spec)` → (model, info) | `common.py` |

## Setup

```bash
pip install -r requirements.txt
```

Seeds are fixed at 0. Data goes in `DATA_DIR` (default `./data`):

```
data/div2k_train.u8, div2k_train.json, div2k_val512/   (from prepare_data.py)
data/kodak/kodim01.png ... kodim24.png
```

## Training on Kaggle (GPU T4)

In a notebook with Internet on, the prepared data attached and, after the first session,
the previous session's output attached:

```bash
!git clone --depth 1 https://github.com/Ahmedkhalifa1999/Lightweight-Learned-Image-Compression.git repo
!pip install -q compressai==1.2.8 pytorch-msssim==1.0.0
!mkdir -p /kaggle/working/runs && cp -r /kaggle/input/<previous-output>/runs/* /kaggle/working/runs/
!cd repo && DATA_DIR=/kaggle/input/<data> RUNS_DIR=/kaggle/working/runs \
   python train.py --width 64 --lmbda 0.0035 --B <B> --T-hours <T> --resume --stop-after-hours 11.5
```

In the **first session** of a run, leave out the `cp` line and `--resume`: `--resume` without a
saved `latest.pth.tar` raises `FileNotFoundError`, and leaving it out once one exists raises
`FileExistsError`, so a run can't be overwritten by mistake.

Or from Python, in the same notebook (put `repo` first on the path, since Kaggle also has an
unrelated `evaluate` package installed):

```python
import os, sys
os.environ["DATA_DIR"] = "/kaggle/input/<data>"
os.environ["RUNS_DIR"] = "/kaggle/working/runs"
sys.path.insert(0, "repo")
from train import train
train(64, 0.0035, B=216000, T_hours=12, resume=True, stop_after_hours=11.5)  # resume=False in the first session
```

Set the environment variables before the import, because `common.py` reads them on import.

**Two GPUs ("GPU T4 x2").** Train two λ values of the same width at once, one per GPU:

```bash
!cd repo && DATA_DIR=... RUNS_DIR=... python train.py --width 64 --lmbda 0.0018 0.0035 \
   --gpus 0 1 --B <B> --T-hours <T> --resume --stop-after-hours 11.5
```

```python
from train import train_parallel
train_parallel(64, [0.0018, 0.0035], gpus=(0, 1), B=216000, T_hours=12, resume=True,
               stop_after_hours=11.5)
```

Each run is a separate process, with half the CPU's data workers, and its output lines are
prefixed `[gpu0]` / `[gpu1]`. Always pair runs of the same width, and time with the same GPUs
(`--time-minutes 30 --gpus 0 1`), so r_w, B and T are measured under the conditions the runs
train in. Use either one GPU or two for the whole study, not a mix.

Run it with "Save & Run All" so `/kaggle/working`
is kept as the output. For evaluation, copy `B_weights.pth.tar` and `T_weights.pth.tar` of
each run to `runs/<run>/`: the trained model without the optimizer states, a third of the
size of `B.pth.tar` / `T.pth.tar`. `load_model()` reads either and gives the same model.

## Order

1. `python prepare_data.py ...`
2. Training: [`notebooks/train.ipynb`](notebooks/train.ipynb) on Kaggle, one committed session
   after another, each continuing from the previous version's output. It copies the training
   data to local disk first (`/kaggle/input` is read lazily and starves the GPU otherwise),
   then works through the 12 runs: W128, W64, W32, one λ per GPU at a time.
   - T = (H − overhead) / slots, fixed before the first session (H = the M2 quota; 12 slots on
     one GPU, 6 on two).
   - B = r_128 · T is measured, not estimated: W128 trains first without B, so its iteration
     count at T is its own B, and `b_from_w128()` gives B for W64 and W32 as the mean over the
     four W128 runs. No separate timing run; each run's it/s is in its `log.csv`.
4. `evaluate.py`, then `bdrate.py`, then `plots.py`.

## Tests

```bash
python -m unittest discover -s tests
```

`tests/test_evaluate.py` checks `evaluate.py` on small synthetic images (no Kodak or downloads):
the JPEG sweep and CSV format, the learned bitstream (header + y + z) decoding to the right
image, padding, metrics and error cases.
