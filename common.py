"""Shared by training and evaluation. Changes here need both of us to agree.

Contents:
    Paths and constants used by every script, including the model variants (VARIANTS).
    Checkpoint, ModelInfo, ResultRow: the dicts passed between training and evaluation.
    build_model(), run_name(), seed_everything(), load_model().
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict

import numpy as np
import torch
from compressai.layers import GDN
from compressai.models import ScaleHyperprior
from compressai.models.utils import deconv
from compressai.zoo import bmshj2018_hyperprior
from torch import nn

# --- paths: DATA_DIR and RUNS_DIR can be overridden by environment variables ----------------
# (e.g. on Kaggle, where data is under /kaggle/input and outputs must go to /kaggle/working).
# The environment variables are read once, when this module is first imported.
ROOT = Path(__file__).resolve().parent                     # the repository folder
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))  # datasets (gitignored)
RUNS_DIR = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))  # checkpoints and logs (gitignored)
RESULTS_DIR = ROOT / "results"                              # per-image CSVs and figures

# --- experiment grid -------------------------------------------------------------------------
# Rate-distortion weights. They equal CompressAI's MSE models at qualities 1-4, so the
# pretrained model "bmshj2018-q<q>" was trained with LAMBDAS[q - 1].
LAMBDAS: tuple[float, ...] = (0.0018, 0.0035, 0.0067, 0.0130)


class Variant(NamedTuple):
    """Architecture of a model variant: a ScaleHyperprior(N, M), possibly with its own g_s."""

    N: int    # filters per transform layer
    M: int    # latent channels
    decoder: Literal["uniform", "tapered"]  # synthesis transform g_s (see build_model())


# Variant name -> architecture. The name is the run-name prefix (see run_name()).
# Width sweep: M/N = 1.5 as in Balle et al.'s low-rate model (W128).
# Ablation around W64: the latent channels (M = 48, 192), and a tapered decoder (t64).
VARIANTS: dict[str, Variant] = {
    "w32": Variant(32, 48, "uniform"),
    "w64": Variant(64, 96, "uniform"),
    "w96": Variant(96, 144, "uniform"),
    "w128": Variant(128, 192, "uniform"),
    "w64m48": Variant(64, 48, "uniform"),
    "w64m192": Variant(64, 192, "uniform"),
    "t64": Variant(64, 96, "tapered"),
}
# g_s channels of the tapered decoder at 1/8, 1/4 and 1/2 resolution: wide where the image is
# small, narrow where it is large. Its convolutions cost the same MACs as W64's uniform g_s.
TAPERED_CHANNELS: tuple[int, int, int] = (128, 80, 32)
# Width tag -> (N, M) of the first three variants. Kept only until the evaluation scripts use
# VARIANTS instead; then it goes.
WIDTHS: dict[int, tuple[int, int]] = {32: (32, 48), 64: (64, 96), 128: (128, 192)}
JPEG_QUALITIES = range(5, 100, 5)  # 5, 10, ..., 95 (the end value 100 is excluded)
# All training and timing runs must use this GPU, so the equal-time comparison is fair.
# The string is what torch.cuda.get_device_name() returns for a Kaggle T4.
TRAIN_GPU = "Tesla T4"

# Which checkpoint of a run a file holds (its file name is <reading>.pth.tar):
#   "B"      after B iterations (equal-iteration comparison)
#   "T"      after T hours of training (equal-time comparison)
#   "end"    when training converged or hit the iteration cap
#   "latest" the most recent state, overwritten at every validation, used to resume
# Literal makes a type checker accept only these four strings.
Reading = Literal["B", "T", "end", "latest"]


class Weights(TypedDict):
    """Dict saved with torch.save at RUNS_DIR/<run_name>/<reading>_weights.pth.tar.

    The trained model and its description, without the optimizer and scheduler states: all
    that load_model() reads. train.py writes one next to each B, T and end checkpoint; it is
    about a third of the size, so it is the file to download for evaluation.
    """

    state_dict: dict[str, torch.Tensor]  # model.state_dict(): the trained weights
    variant: str               # a key of VARIANTS. Missing in files written before variants
                               # existed; load_model() then reads them as f"w{width}".
    N: int                     # filters per transform layer (see VARIANTS)
    M: int                     # latent channels (see VARIANTS)
    width: int                 # equal to N
    lmbda: float               # rate-distortion weight the run trains with
    iteration: int             # training iterations completed
    reading: Reading           # which checkpoint this is
    gpu_name: str              # torch.cuda.get_device_name() of the session that wrote it
    elapsed_s: float           # training time only: excludes validation and checkpoint writing


class Checkpoint(Weights):
    """Dict saved with torch.save at RUNS_DIR/<run_name>/<reading>.pth.tar.

    Weights plus the optimizer and scheduler states, which are needed only for resuming.
    Written by train.py, read by train.py when resuming; load_model() reads it too.
    """

    optimizer: dict[str, Any]       # state_dict() of the Adam optimizer for the main loss
    aux_optimizer: dict[str, Any]   # state_dict() of the Adam optimizer for CompressAI's aux loss
    scheduler: dict[str, Any]       # state of the plateau LR schedule and stopping rule


class ModelInfo(TypedDict):
    """Description of a loaded model, returned by load_model()."""

    model_id: str            # "w64_l0.0035_B" (ours) or "bmshj2018-q3" (pretrained)
    family: Literal["ours", "pretrained"]  # trained by us, or CompressAI's pretrained weights
    variant: str | None      # a key of VARIANTS; None for pretrained
    width: int | None        # N; None for pretrained
    lmbda: float             # rate-distortion weight the model was trained with
    reading: Reading | None  # which checkpoint; None for pretrained


class ResultRow(TypedDict):
    """One image evaluated with one model: a row of results/<dataset>/<model_id>.csv."""

    image: str               # file stem, e.g. "kodim01"
    model_id: str            # "jpeg_q50", "bmshj2018-q3" or "w64_l0.0035_B"
    family: Literal["jpeg", "pretrained", "ours"]  # which kind of codec
    variant: str | None      # a key of VARIANTS for ours; None otherwise. CSVs written before
                             # variants existed lack this column (bdrate.py reads them as w<width>).
    width: int | None        # width tag for ours; None otherwise
    lmbda: float | None      # rate-distortion weight for learned models; None for JPEG
    quality: int | None      # JPEG quality, or pretrained quality; None for ours
    reading: Reading | None  # which checkpoint for ours; None otherwise
    num_bytes: int           # length of the real bitstream, headers included
    bpp: float               # 8 * num_bytes / (H * W) of the original image
    psnr: float              # dB, 8-bit RGB
    msssim_db: float         # -10 * log10(1 - MS-SSIM)


# CSV header, in the order the fields are declared in ResultRow, so the two always match.
CSV_COLUMNS: list[str] = list(ResultRow.__annotations__)


def build_model(variant: str) -> ScaleHyperprior:
    """An untrained model of one of the VARIANTS. Training and load_model() both use it.

    "uniform" is CompressAI's ScaleHyperprior(N, M) as it is. "tapered" (t64) replaces its
    g_s with one whose channels shrink as the resolution grows (TAPERED_CHANNELS). The layers
    keep the default g_s's order, so the state_dict keys are the same as W64's.

    Args:
        variant: A key of VARIANTS, e.g. "w64" or "t64".

    Returns:
        The model, in train mode, on the CPU.

    Raises:
        ValueError: variant is not a key of VARIANTS.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, got {variant!r}")
    N, M, decoder = VARIANTS[variant]
    model = ScaleHyperprior(N, M)
    if decoder == "tapered":
        c8, c4, c2 = TAPERED_CHANNELS
        model.g_s = nn.Sequential(deconv(M, c8), GDN(c8, inverse=True),    # 1/8 resolution
                                  deconv(c8, c4), GDN(c4, inverse=True),   # 1/4
                                  deconv(c4, c2), GDN(c2, inverse=True),   # 1/2
                                  deconv(c2, 3))
    return model


def run_name(variant: str, lmbda: float) -> str:
    """Name of a training run, used for its folder under RUNS_DIR and in model ids.

    Args:
        variant: A key of VARIANTS, e.g. "w64" or "t64".
        lmbda: Rate-distortion weight, e.g. 0.0035.

    Returns:
        The run name, e.g. run_name("w64", 0.0035) == "w64_l0.0035".
    """
    return f"{variant}_l{lmbda:.4f}"  # 4 decimals, so 0.013 is written "0.0130" like the grid


def seed_everything(seed: int = 0) -> None:
    """Seed Python's, NumPy's and PyTorch's (CPU and CUDA) random generators.

    Call once at the start of training. DataLoader workers need their own seeding.

    Args:
        seed: The seed. The project uses 0 everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def load_model(spec: str | Path, device: str | torch.device = "cpu") -> tuple[ScaleHyperprior, ModelInfo]:
    """Load one of our checkpoints or a CompressAI pretrained model, ready to compress.

    Use it for every learned model that is evaluated, so all of them are loaded the same way:

        model, info = load_model("runs/w64_l0.0035/B_weights.pth.tar")
        model, info = load_model("bmshj2018-q3")
        out = model.compress(x)   # x: float tensor (1, 3, H, W) in [0, 1], H and W multiples of 64

    Args:
        spec: "bmshj2018-q1" to "bmshj2018-q4" for CompressAI's pretrained scale-hyperprior
            (MSE) models, which downloads their weights on first use. Anything else is read
            as the path of a file written by train.py: <reading>_weights.pth.tar (see
            Weights) or the full <reading>.pth.tar (see Checkpoint). Both give the same
            model and info.
        device: Device to move the model to. Evaluation uses the CPU.

    Returns:
        (model, info). The model is in eval mode (rounding instead of noise) and its entropy
        coder tables are built, so compress() and decompress() work. info describes the
        model (see ModelInfo).

    Raises:
        ValueError: A pretrained quality outside 1-4 (only those match our lambdas), or a
            checkpoint whose variant is not in VARIANTS.
        FileNotFoundError: The checkpoint path does not exist.
        KeyError: The file lacks a key listed in Weights (other than variant).
    """
    spec = str(spec)  # accept a Path as well as a string
    if spec.startswith("bmshj2018-q"):
        q = int(spec.removeprefix("bmshj2018-q"))  # "bmshj2018-q3" -> 3
        if not 1 <= q <= len(LAMBDAS):
            raise ValueError(f"pretrained quality must be 1-{len(LAMBDAS)}, got {q}")
        # Builds the model and downloads its weights (cached after the first call).
        model = bmshj2018_hyperprior(quality=q, metric="mse", pretrained=True)
        info: ModelInfo = {"model_id": spec, "family": "pretrained", "variant": None,
                           "width": None, "lmbda": LAMBDAS[q - 1], "reading": None}
    else:
        # map_location="cpu": a checkpoint saved on the GPU also loads on a machine without one.
        # weights_only=True: load only tensors and plain values, never run pickled code.
        ckpt = torch.load(spec, map_location="cpu", weights_only=True)
        # Files from before the variants have no "variant": they are w32, w64 or w128.
        variant = ckpt.get("variant", f"w{ckpt['width']}")
        model = build_model(variant)               # untrained model of the right architecture
        model.load_state_dict(ckpt["state_dict"])  # then the trained weights
        info = {"model_id": f"{run_name(variant, ckpt['lmbda'])}_{ckpt['reading']}",
                "family": "ours", "variant": variant, "width": ckpt["width"],
                "lmbda": ckpt["lmbda"], "reading": ckpt["reading"]}
    # Build the entropy coder's lookup tables, which training does not create. Without them
    # compress() fails. force=True rebuilds them even if some already exist.
    model.update(force=True)
    # eval(): quantize by rounding (training adds uniform noise instead).
    return model.eval().to(device), info
