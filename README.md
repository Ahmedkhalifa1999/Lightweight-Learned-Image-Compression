# Lightweight Learned Image Compression for Laptop-Class Training

DIP Project A.1. Ahmed Khalifa and Moatsm Eldeeb.

We train CompressAI's `ScaleHyperprior` (Ballé et al. 2018) in seven variants, each at
λ ∈ {0.0018, 0.0035, 0.0067, 0.0130}: 28 runs, all on a Kaggle T4. We compare them on Kodak and
Tecnick against JPEG 4:2:0 and CompressAI's pretrained `bmshj2018-hyperprior` models.

| Variant | N | M | Synthesis transform `g_s` |
|---|---|---|---|
| `w32` | 32 | 48 | uniform |
| `w64` | 64 | 96 | uniform |
| `w96` | 96 | 144 | uniform |
| `w128` | 128 | 192 | uniform (Ballé et al.'s low-rate model) |
| `w64m48` | 64 | 48 | uniform |
| `w64m192` | 64 | 192 | uniform |
| `t64` | 64 | 96 | tapered: 128, 80 and 32 channels at 1/8, 1/4 and 1/2 resolution |

`w32` to `w128` are the width sweep. The ablation around `w64` changes the latent channels
(`w64m48`, `w64m192`) and the decoder's shape (`t64`). Each run keeps two checkpoints: **B**
after B = 103,924 iterations (equal iterations) and **T** after T = 4 h of training (equal
time). Run names are `<variant>_l<λ>`, e.g. `w64m48_l0.0035`.

## Files

| File | Owner | What it does |
|---|---|---|
| `common.py` | both | Paths, constants, variants, `build_model()`, `load_model()`, checkpoint keys, CSV columns |
| `prepare_data.py` | Ahmed | DIV2K memmap and the 512×512 validation crops |
| `train.py` | Ahmed | Training, B/T checkpoints, resume, timing mode |
| `evaluate.py` | Moatsm | JPEG and learned codecs → per-image CSVs |
| `bdrate.py` | Moatsm | BD-rate tables |
| `plots.py` | Moatsm | RD curves |
| `report_results.py` | Ahmed | Training summary, RD tables, complexity, BD-rate against decoder cost, CPU decode timing, reference checks, qualitative crops, training curves |
| `notebooks/` | Ahmed | Kaggle notebooks: `prepare_data.ipynb` (data) and `train.ipynb` (training) |
| `refs/` | Ahmed | Four Kodak reference curves copied from CompressAI's `results/image/kodak` (its license in `refs/LICENSE`), read by `report_results.py --refs refs` |
| `tests/` | both | Unit tests |

Each file's docstring has its spec. Every script also works as an import:

| Function | File |
|---|---|
| `prepare_train(src)`, `prepare_val(src)` | `prepare_data.py` |
| `train(variant, lmbda, B, T_hours, phase, resume, stop_after_hours, gpu)` | `train.py` |
| `train_parallel(variant, lmbdas, gpus, B, T_hours, ...)`: one λ per GPU | `train.py` |
| `time_throughput(variant, lmbda, minutes, gpu)` → it/s | `train.py` |
| `time_throughput_parallel(variant, gpus, lmbda, minutes)` → it/s per GPU | `train.py` |
| `b_from_w128(runs_dir)` → B | `train.py` |
| `budget(H_hours, r_128, gpus, overhead_hours)` → (T_hours, B) | `train.py` |
| `evaluate(models, dataset)` → rows | `evaluate.py` |
| `bd_rate(...)`, `bd_tables(dataset)` → rows | `bdrate.py` |
| `plot_rd(dataset)` → PDF paths | `plots.py` |
| `build_model(variant)` → model, `run_name(variant, lmbda)` → name | `common.py` |
| `load_model(spec)` → (model, info) | `common.py` |

## Setup

```bash
pip install -r requirements.txt
```

Seeds are fixed at 0. Folders, relative to the repository:

```
data/      DATA_DIR (default ./data)
           div2k_train.u8, div2k_train.json, div2k_val512/   from prepare_data.py (training only)
           kodak/kodim01.png ... kodim24.png
           tecnick/RGB_OR_1200x1200_001.png ... RGB_OR_1200x1200_100.png
runs/      RUNS_DIR (default ./runs): what train.py writes
results/   per-image CSVs, tables and figures; results/runs/<run>/ holds the trained weights
```

## Data

| Set | Use | Source |
|---|---|---|
| DIV2K | training (800 images), validation (100 centre crops) | `DIV2K_train_HR.zip` and `DIV2K_valid_HR.zip` from <http://data.vision.ee.ethz.ch/cvl/DIV2K/> (academic research only) |
| Kodak | test, 24 images, 768×512 | <http://r0k.us/graphics/kodak/> |
| Tecnick | test, 100 images, 1200×1200 RGB | `TESTIMAGES/RGB/RGB_OR_1200x1200/` in the TESTIMAGES old-sampling archive `testimages.zip` |

```bash
wget -P data http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
unzip -q data/DIV2K_train_HR.zip -d data/div2k && unzip -q data/DIV2K_valid_HR.zip -d data/div2k
python prepare_data.py --train-src data/div2k/DIV2K_train_HR --valid-src data/div2k/DIV2K_valid_HR

mkdir -p data/kodak
for i in $(seq -w 1 24); do wget -q -P data/kodak http://r0k.us/graphics/kodak/kodak/kodim$i.png; done

wget -O data/testimages.zip https://sourceforge.net/projects/testimages/files/OLD/OLD_SAMPLING/testimages.zip/download
unzip -q -j data/testimages.zip 'TESTIMAGES/RGB/RGB_OR_1200x1200/*.png' -d data/tecnick
```

The downloads stay in `data/`, which git ignores. `prepare_data.py` writes to `DATA_DIR` (or
`--out-dir`). On Kaggle,
[`notebooks/prepare_data.ipynb`](notebooks/prepare_data.ipynb) runs these steps into
`/kaggle/working` and checks the result: the memmap's pixels against the PNGs, the exact centre
crops, and the image counts and sizes. Its output is the data input of the training notebook.

## Training on Kaggle (GPU T4)

We trained with [`notebooks/train.ipynb`](notebooks/train.ipynb) on "GPU T4 x2" with Internet
on, the prepared data attached and, from the second session on, the previous version's output
attached. Run it with "Save & Run All", so `/kaggle/working` is kept as the output. Each session
trains one variant, two λ values at a time (one per GPU), in the order `w128`, `w64`, `w32`,
`w64m48`, `w64m192`, `t64`, `w96`. Runs already finished in the attached output are skipped.

- **T** = 4 h, set once before the first session (`T_HOURS` in the notebook).
- **B**: W128 trains first, without B, so its iteration count at T is B. `b_from_w128()` gives
  B for every other variant as the mean over the four W128 runs: 103,924 iterations. W128's B
  and T checkpoints are therefore the same model.
- `train.py` refuses any GPU but a Tesla T4, so the equal-time comparison is fair.

The notebook calls `train.py`. By hand, in a Kaggle notebook:

```bash
!git clone --depth 1 https://github.com/Ahmedkhalifa1999/Lightweight-Learned-Image-Compression.git repo
!pip install -q compressai==1.2.8 pytorch-msssim==1.0.0
!mkdir -p /kaggle/working/runs && cp -r /kaggle/input/<previous-output>/runs/* /kaggle/working/runs/
!cd repo && DATA_DIR=/kaggle/input/<data> RUNS_DIR=/kaggle/working/runs \
   python train.py --variant w64 --lmbda 0.0018 0.0035 --gpus 0 1 --B 103924 --T-hours 4 \
   --resume --stop-after-hours 11.5
```

With one λ and one GPU, give one `--lmbda` and leave out `--gpus`. In the **first session** of
a run, leave out the `cp` line and `--resume`: `--resume` without a saved `latest.pth.tar`
raises `FileNotFoundError`, and leaving it out once one exists raises `FileExistsError`, so a
run can't be overwritten by mistake.

Or from Python, in the same notebook (put `repo` first on the path, since Kaggle also has an
unrelated `evaluate` package installed):

```python
import os, sys
os.environ["DATA_DIR"] = "/kaggle/input/<data>"
os.environ["RUNS_DIR"] = "/kaggle/working/runs"
sys.path.insert(0, "repo")
from train import train_parallel
train_parallel("w64", [0.0018, 0.0035], gpus=(0, 1), B=103924, T_hours=4, resume=True,
               stop_after_hours=11.5)  # resume=False in the first session
```

Set the environment variables before the import, because `common.py` reads them on import.
With two GPUs, each run is a separate process with half the CPU's data workers, and its output
lines are prefixed `[gpu0]` / `[gpu1]`. Pair runs of the same variant, and keep the same GPU
setup for the whole study.

For evaluation, copy `B_weights.pth.tar`, `T_weights.pth.tar` and `log.csv` of each run to
`results/runs/<run>/`, and `end_weights.pth.tar` of a run that converged before T:
`report_results.py` reads the iteration it converged at from it. The weights files are the
trained model without the optimizer states, a third of the size of `B.pth.tar` / `T.pth.tar`;
`load_model()` reads either and gives the same model.

## Evaluation

On the CPU, with the weights in `results/runs/` and `DATA_DIR` holding `kodak/` and `tecnick/`:

```bash
export DATA_DIR=data
for d in kodak tecnick; do
  python evaluate.py --dataset $d --models jpeg bmshj2018-q1 bmshj2018-q2 bmshj2018-q3 bmshj2018-q4
  python evaluate.py --dataset $d --models results/runs/*/B_weights.pth.tar results/runs/*/T_weights.pth.tar
  python bdrate.py --dataset $d
  python plots.py --dataset $d
done
python report_results.py --refs refs
```

`evaluate.py`, `bdrate.py` and `plots.py` write into `results/`. `report_results.py` reads and
writes `--results-dir` (default `results/`), and `--only` runs single sections, e.g.
`--only complexity tradeoff`. The decode timing (`decode`, `indexes`) runs last and needs an
otherwise idle machine on mains power with sleep off.

Outputs in `results/`:

| File | Contents |
|---|---|
| `kodak/*.csv`, `tecnick/*.csv` | Per-image results of every model: 19 JPEG qualities, 4 pretrained, 56 of ours (28 runs × B, T) |
| `rd_points_<dataset>.csv` | Each model's averages (bpp, PSNR, MS-SSIM dB) |
| `bdrate_<dataset>.csv` | BD-rates against JPEG, within each comparison group, and between variants with the same M, each with its quality range |
| `bdrate_vs_kmac_<dataset>_<metric>.csv` | Per variant at T: BD-rate against one anchor over one range, and decoder kMAC/pixel |
| `training_summary.csv` | Per run: iterations and hours at B and T, throughput and its drift, LR halvings, validation at T, GPU |
| `complexity.csv` | Per variant: parameters, encoder and decoder kMAC/pixel at 768×512 |
| `decode_time.csv` | Per model at T (and pretrained): CPU decode time per Kodak image at 4 threads, real vs estimated bpp |
| `index_saving.csv` | One model per variant: decode time with CompressAI's index computation against `bucketize` |
| `reference_check.csv` | Our JPEG and pretrained results against CompressAI's published ones; BD-rates against the Ballé and ELIC papers |
| `qualitative.csv` | bpp and quality of every crop in the qualitative figures |
| `figures/` | RD curves per dataset, group, metric and reading; BD-rate against decoder cost; Kodak curves with the published Ballé and ELIC curves; qualitative crops, including failure cases; training curves |

## Tests

```bash
python -m unittest discover -s tests
```

`tests/test_evaluate.py` runs 19 tests in about a minute on the CPU, with no downloads:
`evaluate.py` on small synthetic images (JPEG sweep and CSV format, the bitstream round trip,
bit-exact decoding with the faster index computation, padding, metrics, error cases), BD-rate
curve names and anchors, every variant's build, the tapered decoder's channels and MACs,
checkpoint reloading (including checkpoints from before the variants), a few training steps of
every variant, and `train.py`'s argument checks.
