"""Shared by training and evaluation. Changes here need both of us to agree.

Contents:
    Paths and constants used by every script.
    Checkpoint, ModelInfo, ResultRow: the dicts passed between training and evaluation.
    run_name(), seed_everything(), load_model().
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import torch
from compressai.models import ScaleHyperprior
from compressai.zoo import bmshj2018_hyperprior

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
# Width tag -> (N, M). N = filters per transform layer, M = latent channels; M/N = 1.5 as in
# Balle et al.'s low-rate model (W128).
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
    N: int                     # filters per transform layer (see WIDTHS)
    M: int                     # latent channels (see WIDTHS)
    width: int                 # width tag: 32, 64 or 128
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
    width: int | None        # width tag; None for pretrained
    lmbda: float             # rate-distortion weight the model was trained with
    reading: Reading | None  # which checkpoint; None for pretrained


class ResultRow(TypedDict):
    """One image evaluated with one model: a row of results/<dataset>/<model_id>.csv."""

    image: str               # file stem, e.g. "kodim01"
    model_id: str            # "jpeg_q50", "bmshj2018-q3" or "w64_l0.0035_B"
    family: Literal["jpeg", "pretrained", "ours"]  # which kind of codec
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


def run_name(width: int, lmbda: float) -> str:
    """Name of a training run, used for its folder under RUNS_DIR and in model ids.

    Args:
        width: Model width tag (a key of WIDTHS: 32, 64 or 128).
        lmbda: Rate-distortion weight, e.g. 0.0035.

    Returns:
        The run name, e.g. run_name(64, 0.0035) == "w64_l0.0035".
    """
    return f"w{width}_l{lmbda:.4f}"  # 4 decimals, so 0.013 is written "0.0130" like the grid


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
        ValueError: A pretrained quality outside 1-4 (only those match our lambdas).
        FileNotFoundError: The checkpoint path does not exist.
        KeyError: The file lacks a key listed in Weights.
    """
    spec = str(spec)  # accept a Path as well as a string
    if spec.startswith("bmshj2018-q"):
        q = int(spec.removeprefix("bmshj2018-q"))  # "bmshj2018-q3" -> 3
        if not 1 <= q <= len(LAMBDAS):
            raise ValueError(f"pretrained quality must be 1-{len(LAMBDAS)}, got {q}")
        # Builds the model and downloads its weights (cached after the first call).
        model = bmshj2018_hyperprior(quality=q, metric="mse", pretrained=True)
        info: ModelInfo = {"model_id": spec, "family": "pretrained", "width": None,
                           "lmbda": LAMBDAS[q - 1], "reading": None}
    else:
        # map_location="cpu": a checkpoint saved on the GPU also loads on a machine without one.
        # weights_only=True: load only tensors and plain values, never run pickled code.
        ckpt = torch.load(spec, map_location="cpu", weights_only=True)
        model = ScaleHyperprior(ckpt["N"], ckpt["M"])  # untrained model of the right size
        model.load_state_dict(ckpt["state_dict"])      # then the trained weights
        info = {"model_id": f"{run_name(ckpt['width'], ckpt['lmbda'])}_{ckpt['reading']}",
                "family": "ours", "width": ckpt["width"], "lmbda": ckpt["lmbda"],
                "reading": ckpt["reading"]}
    # Build the entropy coder's lookup tables, which training does not create. Without them
    # compress() fails. force=True rebuilds them even if some already exist.
    model.update(force=True)
    # eval(): quantize by rounding (training adds uniform noise instead).
    return model.eval().to(device), info
