"""Shared by training and evaluation. Changes here need both of us to agree."""
import os
import random
from pathlib import Path

import numpy as np
import torch
from compressai.models import ScaleHyperprior
from compressai.zoo import bmshj2018_hyperprior

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))
RESULTS_DIR = ROOT / "results"

LAMBDAS = (0.0018, 0.0035, 0.0067, 0.0130)   # = CompressAI MSE qualities 1-4
WIDTHS = {32: (32, 48), 64: (64, 96), 128: (128, 192)}  # width -> (N, M), M/N = 1.5
JPEG_QUALITIES = range(5, 100, 5)
TRAIN_GPU = "Tesla T4"  # all training and timing runs (Kaggle)

# Checkpoint: a dict saved with torch.save at runs/<run_name>/<reading>.pth.tar,
# reading in {"B", "T", "end", "latest"}. Keys:
#   state_dict, N, M, width, lmbda, iteration, reading, gpu_name,
#   elapsed_s (training time only: excludes validation and checkpoint writing),
#   optimizer, aux_optimizer, scheduler (for resuming)

# Per-image results: results/<dataset>/<model_id>.csv with these columns.
# bpp from the real bitstream; psnr and msssim_db in dB.
CSV_COLUMNS = ["image", "model_id", "family", "width", "lmbda", "quality", "reading",
               "num_bytes", "bpp", "psnr", "msssim_db"]


def run_name(width, lmbda):
    """e.g. 'w64_l0.0035'."""
    return f"w{width}_l{lmbda:.4f}"


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(spec, device="cpu"):
    """'bmshj2018-q1'..'bmshj2018-q4' or a checkpoint path -> (model, info).

    The model is in eval mode with its entropy coder updated, ready for compress().
    info: model_id ('w64_l0.0035_B' or 'bmshj2018-q3'), family ('ours' | 'pretrained'),
    width, lmbda, reading.
    """
    spec = str(spec)
    if spec.startswith("bmshj2018-q"):
        q = int(spec.removeprefix("bmshj2018-q"))
        model = bmshj2018_hyperprior(quality=q, metric="mse", pretrained=True)
        info = {"model_id": spec, "family": "pretrained", "width": None,
                "lmbda": LAMBDAS[q - 1], "reading": None}
    else:
        ckpt = torch.load(spec, map_location="cpu", weights_only=True)
        model = ScaleHyperprior(ckpt["N"], ckpt["M"])
        model.load_state_dict(ckpt["state_dict"])
        info = {"model_id": f"{run_name(ckpt['width'], ckpt['lmbda'])}_{ckpt['reading']}",
                "family": "ours", "width": ckpt["width"], "lmbda": ckpt["lmbda"],
                "reading": ckpt["reading"]}
    model.update(force=True)
    return model.eval().to(device), info
