"""Train one ScaleHyperprior run. OWNER: Ahmed.
Start from CompressAI's examples/train.py.

    python train.py --variant w64 --lmbda 0.0035 --B 103924 --T-hours 4 [--resume]
    python train.py --variant w64 --lmbda 0.0067 --time-minutes 30        # Week-4 timing

--variant is a key of common.VARIANTS (w32, w64, w96, w128, w64m48, w64m192, t64).

Two GPUs (Kaggle "GPU T4 x2"): give one lambda per GPU. Both runs are the same variant, so
they share the machine's CPUs the same way, and each gets half the data workers:

    python train.py --variant w64 --lmbda 0.0018 0.0035 --gpus 0 1 --B 103924 --T-hours 4
    python train.py --variant w64 --lmbda 0.0067 --time-minutes 30 --gpus 0 1   # timing, paired

Use the same --gpus for the timing as for the runs, so r_w is measured under the conditions
the runs train in.

Training (M1): Adam 1e-4, batch 8, random 256x256 crops from the DIV2K memmap (seed 0, no
flips), loss = lambda * 255^2 * MSE + bpp. Aux loss: separate Adam at 1e-3; clip grad norm 1.0.

Every 5,000 iterations, validate on the 100 crops in eval mode (rate from likelihoods) and log
val loss, bpp, PSNR, iteration, elapsed_s, lr, it/s, GPU clock. Save runs/<run>/latest.pth.tar.

LR schedule (M1): halve the LR when val loss hasn't improved by >= 0.1% for 5 validations.
Converged: this happens again after the 3rd halving. Cap: 1e6 iterations.

Checkpoints (keys in common.py):
  B    when iteration == --B. Without --B (W128 only), B is saved together with T: B is
       defined as the iterations W128 completes in T, so W128 trained first and
       b_from_w128() read B for the other variants from its T checkpoints (103,924).
  T    when elapsed_s >= --T-hours (elapsed_s excludes validation and checkpoint writing)
  end  converged or cap (--phase converge, M3)
  If training converges before B or T, the final state is also saved as that checkpoint.
  B, T and end also get <reading>_weights.pth.tar: the same model without the optimizer and
  scheduler states (common.Weights), a third of the size, for evaluation.
First pass (M2) stops once both B and T exist.

Kaggle: refuse to run unless the GPU is TRAIN_GPU. --stop-after-hours saves latest and exits
before the session limit. --resume continues from latest, elapsed_s included.

--time-minutes: train with no validation or checkpoints, discard the first 2 minutes, print
iterations per second (r_w). Then budget(): T = (H - overhead) / slots and B = r_128 * T.
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
from compressai.losses import RateDistortionLoss
from compressai.models import ScaleHyperprior
from compressai.optimizers import net_aux_optimizer
from PIL import Image
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from common import (DATA_DIR, LAMBDAS, RUNS_DIR, TRAIN_GPU, VARIANTS, Checkpoint, Reading,
                    Weights, build_model, run_name, seed_everything)

# --- training settings (M1) -----------------------------------------------------------------
SEED = 0
BATCH_SIZE = 8
PATCH = 256                  # training crops are PATCH x PATCH
LR = 1e-4                    # main Adam
AUX_LR = 1e-3                # aux Adam (CompressAI's entropy-bottleneck quantiles)
CLIP_NORM = 1.0
VAL_EVERY = 5_000            # iterations between validations
VAL_BATCH = 4                # 512x512 validation crops per forward pass
MAX_ITERATIONS = 1_000_000   # iteration cap
PLATEAU_PATIENCE = 5         # validations without improvement before halving the LR
PLATEAU_THRESHOLD = 1e-3     # "improved" = at least 0.1% below the best val loss so far
MAX_HALVINGS = 3             # the next plateau after the 3rd halving means converged
WARMUP_S = 120               # timing mode: seconds discarded before measuring
MAX_WORKERS = 4              # data workers for a run alone on the machine (Kaggle: 4 CPU cores)
TIMING_PREFIX = "r_w="       # timing mode's result line, read back by time_throughput_parallel
B_VARIANT = "w128"           # the only variant that may train without B: its T defines B

LOG_COLUMNS = ["iteration", "elapsed_s", "wall_s", "lr", "it_per_s",
               "train_loss", "train_bpp", "train_mse", "aux_loss",
               "val_loss", "val_bpp", "val_mse", "val_psnr",
               "gpu_name", "gpu_clock_mhz", "gpu_util_pct"]


# --- data ------------------------------------------------------------------------------------
class DIV2KCrops(Dataset[torch.Tensor]):
    """Random PATCH x PATCH crops from the DIV2K memmap written by prepare_data.py.

    Item i is the whole training batch of iteration i: BATCH_SIZE crops drawn with a NumPy
    generator seeded by (SEED, i). The crops therefore depend only on the iteration number,
    not on the number of workers or on where a Kaggle session stopped, so a resumed run sees
    exactly the batches it would have seen without stopping.

    Each crop picks one of the 800 images uniformly, then a uniform top-left corner. No flips.
    Returns a uint8 tensor (BATCH_SIZE, PATCH, PATCH, 3); conversion to float happens on the GPU.
    """

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.arr_path = Path(data_dir) / "div2k_train.u8"
        with open(Path(data_dir) / "div2k_train.json") as fp:
            index = json.load(fp)
        self.offsets = [e["offset"] for e in index]
        self.shapes = [(e["height"], e["width"]) for e in index]
        # Opened lazily in each worker: a memmap pickled to a worker would be copied whole.
        self._arr: np.memmap[Any, np.dtype[np.uint8]] | None = None

    def __len__(self) -> int:
        return MAX_ITERATIONS

    def __getitem__(self, iteration: int) -> torch.Tensor:
        if self._arr is None:
            self._arr = np.memmap(self.arr_path, dtype=np.uint8, mode="r")
        rng = np.random.default_rng([SEED, iteration])
        batch = np.empty((BATCH_SIZE, PATCH, PATCH, 3), dtype=np.uint8)
        for k, i in enumerate(rng.integers(len(self.offsets), size=BATCH_SIZE)):
            h, w = self.shapes[i]
            img = self._arr[self.offsets[i]:self.offsets[i] + h * w * 3].reshape(h, w, 3)
            top = rng.integers(h - PATCH + 1)
            left = rng.integers(w - PATCH + 1)
            batch[k] = img[top:top + PATCH, left:left + PATCH]  # copies only the crop
        return torch.from_numpy(batch)


def default_workers(concurrent_runs: int = 1) -> int:
    """Data workers per run: the CPU cores split evenly between the runs, at most MAX_WORKERS."""
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 1) // concurrent_runs))


def _make_loader(start_iteration: int, num_workers: int) -> DataLoader[torch.Tensor]:
    """Batches for iterations start_iteration, start_iteration + 1, ... up to the cap."""
    return DataLoader(
        DIV2KCrops(),
        batch_size=None,  # each item is already a batch
        sampler=range(start_iteration, MAX_ITERATIONS),  # in order: item = iteration number
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4 if num_workers > 0 else None,
        # fork: workers start instantly and need no re-import (Python 3.14 defaults to
        # forkserver). Safe with CUDA in the parent because the workers never touch the GPU.
        multiprocessing_context="fork" if num_workers > 0 and os.name == "posix" else None,
    )


def _to_model_input(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Turn a loader batch into the model's input: copy it to the GPU, reorder the axes from
    (B, H, W, 3) to (B, 3, H, W), and scale uint8 0-255 to float32 in [0, 1]."""
    x = batch.to(device, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255)


def _load_val(device: torch.device) -> torch.Tensor:
    """The 100 fixed 512x512 validation crops as one uint8 tensor (100, 3, 512, 512) on device."""
    files = sorted((DATA_DIR / "div2k_val512").glob("*.png"))
    if len(files) != 100:
        raise FileNotFoundError(f"expected 100 validation crops in {DATA_DIR / 'div2k_val512'}, "
                                f"found {len(files)}")
    imgs = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(device)


# --- model, optimizers, one training step ----------------------------------------------------
def _train_device(gpu: int = 0) -> torch.device:
    """GPU number `gpu`. Refuses anything but TRAIN_GPU so equal-time comparisons are fair."""
    if not torch.cuda.is_available():
        raise RuntimeError(f"no CUDA GPU; training must run on a {TRAIN_GPU}")
    if not 0 <= gpu < torch.cuda.device_count():
        raise ValueError(f"gpu={gpu}, but there are {torch.cuda.device_count()} GPU(s)")
    device = torch.device("cuda", gpu)
    name = torch.cuda.get_device_name(device)
    if name != TRAIN_GPU:
        raise RuntimeError(f"GPU {gpu} is {name!r}; training must run on a {TRAIN_GPU!r}")
    # Make it the current GPU, so code that uses "the current GPU" (e.g. pin_memory) uses it.
    torch.cuda.set_device(device)
    # Fixed input shapes, so let cuDNN pick the fastest convolution algorithms once.
    torch.backends.cudnn.benchmark = True
    return device


def _build(variant: str, device: torch.device
           ) -> tuple[ScaleHyperprior, torch.optim.Optimizer, torch.optim.Optimizer]:
    """The variant's model (common.build_model()) and its two Adam optimizers, as in
    CompressAI's examples/train.py.

    net_aux_optimizer gives the main optimizer every parameter except the entropy bottleneck's
    `quantiles`, and the aux optimizer only those. Fused Adam (one kernel for all parameters)
    is used on the GPU; it computes the same update as the default Adam.
    """
    model = build_model(variant).to(device)
    fused = device.type == "cuda"
    opts = net_aux_optimizer(model, {"net": {"type": "Adam", "lr": LR, "fused": fused},
                                     "aux": {"type": "Adam", "lr": AUX_LR, "fused": fused}})
    return model, opts["net"], opts["aux"]


def _train_step(model: ScaleHyperprior, criterion: RateDistortionLoss,
                optimizer: torch.optim.Optimizer, aux_optimizer: torch.optim.Optimizer,
                x: torch.Tensor) -> torch.Tensor:
    """One iteration of CompressAI's training loop.

    Returns [loss, bpp, mse, aux_loss] as a GPU tensor. Nothing here calls .item(), so the
    CPU never waits for the GPU and can queue the next iteration while this one runs.
    """
    optimizer.zero_grad(set_to_none=True)
    aux_optimizer.zero_grad(set_to_none=True)
    out = model(x)                 # train mode: uniform noise instead of rounding
    losses = criterion(out, x)     # lambda * 255^2 * MSE + bpp (bpp from the likelihoods)
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
    optimizer.step()
    aux_loss = model.aux_loss()    # fits the entropy bottleneck's quantiles (for compress())
    aux_loss.backward()
    aux_optimizer.step()
    return torch.stack([losses["loss"], losses["bpp_loss"], losses["mse_loss"], aux_loss]).detach()


@torch.no_grad()
def _validate(model: ScaleHyperprior, lmbda: float, val: torch.Tensor) -> dict[str, float]:
    """Mean val loss, bpp, MSE and PSNR over the validation crops, in eval mode.

    Eval mode rounds the latents, and the rate is -log2 of their likelihoods (no bitstream).
    loss and mse use the unclamped reconstruction, matching the training loss. PSNR uses the
    reconstruction clamped and rounded to 8 bits, as evaluation does. Per-image values are
    averaged over the 100 crops.
    """
    model.eval()
    sums = {"loss": 0.0, "bpp": 0.0, "mse": 0.0, "psnr": 0.0}
    for i in range(0, len(val), VAL_BATCH):
        x8 = val[i:i + VAL_BATCH].float()
        x = x8 / 255
        out = model(x)
        num_pixels = x.shape[2] * x.shape[3]
        # bits per image: y's and z's -log2 likelihoods, summed
        bits = torch.stack([-torch.log2(l).flatten(1).sum(1)
                            for l in out["likelihoods"].values()]).sum(0)
        bpp = bits / num_pixels
        mse = (out["x_hat"] - x).pow(2).flatten(1).mean(1)
        x_hat8 = out["x_hat"].clamp(0, 1).mul(255).round()
        mse8 = (x_hat8 - x8).pow(2).flatten(1).mean(1)
        psnr = 10 * torch.log10(255 ** 2 / mse8.clamp_min(1e-10))
        sums["loss"] += (lmbda * 255 ** 2 * mse + bpp).sum().item()
        sums["bpp"] += bpp.sum().item()
        sums["mse"] += mse.sum().item()
        sums["psnr"] += psnr.sum().item()
    model.train()
    return {k: v / len(val) for k, v in sums.items()}


# --- LR schedule and stopping rule -----------------------------------------------------------
def _make_scheduler(optimizer: torch.optim.Optimizer) -> ReduceLROnPlateau:
    """M1's schedule: halve the LR after PLATEAU_PATIENCE validations in a row without a
    PLATEAU_THRESHOLD relative improvement on the best val loss so far.

    torch cuts the LR once more than `patience` validations in a row are bad, so
    patience = PLATEAU_PATIENCE - 1 cuts on the PLATEAU_PATIENCE-th. The best loss is kept
    across cuts and the count of bad validations restarts after each cut.
    """
    return ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                             patience=PLATEAU_PATIENCE - 1, threshold=PLATEAU_THRESHOLD,
                             threshold_mode="rel", cooldown=0)


def _halvings(optimizer: torch.optim.Optimizer) -> int:
    """How many times the LR has been halved, read from the LR itself (LR / 2^k).

    Reading it from the optimizer needs no extra state, so it survives resuming.
    """
    return round(math.log2(LR / optimizer.param_groups[0]["lr"]))


def _schedule_step(scheduler: ReduceLROnPlateau, optimizer: torch.optim.Optimizer,
                   val_loss: float) -> bool:
    """Record one validation loss. Returns True when the run has converged.

    Stopping rule (M1): converged on the next plateau after the MAX_HALVINGS-th halving.
    That plateau is the one on which the scheduler halves the LR for the
    (MAX_HALVINGS + 1)-th time, so the run stops there. That last halving is undone, so the
    log and the end checkpoint show the LR the run actually trained with.
    """
    before = _halvings(optimizer)
    scheduler.step(val_loss)
    after = _halvings(optimizer)
    if after > MAX_HALVINGS:
        for group in optimizer.param_groups:
            group["lr"] *= 2  # undo the halving the scheduler just made; it is never used
        return True
    if after > before:
        print(f"  plateau: LR halved to {optimizer.param_groups[0]['lr']:.3g} "
              f"(halving {after}/{MAX_HALVINGS})")
    return False


# --- timing and logging helpers --------------------------------------------------------------
class Stopwatch:
    """Training time only: paused for validation, checkpoints and anything else not training.

    stop() waits for the GPU to finish the queued work first, so the time counts it.
    """

    def __init__(self, device: torch.device, elapsed_s: float = 0.0) -> None:
        self.device = device
        self.total = elapsed_s
        self.t0: float | None = None

    def start(self) -> None:
        if self.t0 is None:
            self.t0 = time.perf_counter()

    def stop(self) -> None:
        if self.t0 is not None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.total += time.perf_counter() - self.t0
            self.t0 = None

    def elapsed(self) -> float:
        """Approximate while running (no GPU sync); exact after stop()."""
        return self.total + (time.perf_counter() - self.t0 if self.t0 is not None else 0.0)


def _gpu_stats(device: torch.device) -> tuple[float, float]:
    """(SM clock in MHz, utilization in %) of `device` from nvidia-smi; NaN if unavailable.

    The GPU is found by its UUID: nvidia-smi's numbering need not match torch's, and it
    ignores CUDA_VISIBLE_DEVICES. nvidia-smi's utilization covers roughly the last second, so
    call it right after training pauses to describe training rather than validation.
    """
    if device.type != "cuda":
        return math.nan, math.nan
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,clocks.sm,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        for line in out.strip().splitlines():  # one line per GPU: "GPU-<uuid>, clock, util"
            gpu_uuid, clock, util = (v.strip() for v in line.split(","))
            if uuid in gpu_uuid:
                return float(clock), float(util)
        return math.nan, math.nan
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return math.nan, math.nan


def _append_log(path: Path, row: dict[str, Any]) -> None:
    """Append one row to the run's log.csv, writing the header for a new file."""
    new = not path.exists()
    with open(path, "a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=LOG_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _weights(model: ScaleHyperprior, variant: str, lmbda: float, iteration: int,
             reading: Reading, gpu_name: str, elapsed_s: float) -> Weights:
    """The dict train() saves as <reading>_weights.pth.tar (and inside <reading>.pth.tar)."""
    N, M, _ = VARIANTS[variant]
    return {"state_dict": model.state_dict(), "variant": variant, "N": N, "M": M,
            "width": N, "lmbda": lmbda, "iteration": iteration, "reading": reading,
            "gpu_name": gpu_name, "elapsed_s": elapsed_s}


def _save_atomic(obj: Any, path: Path) -> None:
    """torch.save to a temporary file, then rename, so a session killed mid-write never
    leaves a truncated checkpoint behind."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --- public functions ------------------------------------------------------------------------
def train(variant: str, lmbda: float, B: int | None = None, T_hours: float | None = None,
          phase: Literal["first", "converge"] = "first", resume: bool = False,
          stop_after_hours: float | None = None, gpu: int = 0,
          num_workers: int | None = None) -> Path:
    """Train one run, or continue it, writing checkpoints to RUNS_DIR/<run_name>/.

    Call it once per Kaggle session with resume=True from the second session on:

        train("w64", 0.0035, B=103924, T_hours=4, resume=True, stop_after_hours=8.9)

    Behavior (details in the module docstring):
        Validates every 5,000 iterations, appends a row to log.csv and saves latest.pth.tar.
        Saves B.pth.tar at iteration B and T.pth.tar once training time reaches T_hours.
        phase="first" returns once both exist; phase="converge" continues until the
        stopping rule or 1e6 iterations, then saves end.pth.tar.
        If stop_after_hours of wall-clock time pass first, saves latest.pth.tar and returns;
        calling again with resume=True continues where it stopped.

    Args:
        variant: A key of common.VARIANTS, e.g. "w64" or "t64".
        lmbda: Rate-distortion weight, one of common.LAMBDAS.
        B: Iteration of the equal-iteration checkpoint. None: this run's B is its T, so the
            T checkpoint is also saved as B. That is how W128 runs: B is defined as the
            iterations W128 completes in T, so W128's own T checkpoints give B for the other
            variants (see b_from_w128()).
        T_hours: Training time of the equal-time checkpoint, excluding validation and
            checkpoint writing. Required for phase="first".
        phase: "first" for the M2 first pass, "converge" to train on toward convergence (M3).
        resume: Continue from latest.pth.tar (weights, optimizers, schedule, elapsed time).
        stop_after_hours: Wall-clock limit for this call, e.g. just under a Kaggle session.
        gpu: Which GPU to train on. To train two runs at once, use train_parallel().
        num_workers: Data-loading processes; default default_workers(), i.e. all the
            machine's cores up to MAX_WORKERS. train_parallel() passes a share of them.

    Returns:
        The run folder, RUNS_DIR/<run_name>.

    Raises:
        RuntimeError: The GPU is not common.TRAIN_GPU.
        ValueError: variant is not in common.VARIANTS; phase="first" without T_hours, or
            without B for a variant other than w128; no GPU number `gpu`; or latest.pth.tar
            belongs to a different variant or lambda.
        FileNotFoundError: resume=True but there is no latest.pth.tar.
        FileExistsError: resume=False but the run already has a latest.pth.tar.
    """
    wall_start = time.perf_counter()
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, got {variant!r}")
    if phase == "first" and T_hours is None:
        raise ValueError('phase="first" needs T_hours')
    if phase == "first" and B is None and variant != B_VARIANT:
        # Only W128 defines B; another variant without B would save B at its own T, which is
        # a different iteration count, so the equal-iteration reading would be lost.
        raise ValueError(f"{variant} needs B; only {B_VARIANT} may leave it out")
    device = _train_device(gpu)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    workers = default_workers() if num_workers is None else num_workers

    run_dir = RUNS_DIR / run_name(variant, lmbda)
    latest = run_dir / "latest.pth.tar"
    if resume and not latest.exists():
        raise FileNotFoundError(f"resume=True but {latest} does not exist")
    if not resume and latest.exists():
        raise FileExistsError(f"{latest} exists; pass resume=True to continue that run")
    run_dir.mkdir(parents=True, exist_ok=True)

    # --- model, optimizers, schedule: fresh, or restored from latest -------------------------
    seed_everything(SEED)  # the initial weights depend only on the seed
    model, optimizer, aux_optimizer = _build(variant, device)
    criterion = RateDistortionLoss(lmbda=lmbda)  # lambda * 255^2 * MSE + bpp
    scheduler = _make_scheduler(optimizer)
    iteration, elapsed_s = 0, 0.0
    if resume:
        ckpt = torch.load(latest, map_location=device, weights_only=True)
        # A checkpoint from before the variants has no "variant": it is w<width>.
        ckpt_variant = ckpt.get("variant", f"w{ckpt['width']}")
        if (ckpt_variant, ckpt["lmbda"]) != (variant, lmbda):
            raise ValueError(f"{latest} is variant {ckpt_variant}, lambda {ckpt['lmbda']}")
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])          # includes any halved LR
        aux_optimizer.load_state_dict(ckpt["aux_optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        iteration, elapsed_s = ckpt["iteration"], ckpt["elapsed_s"]
        # The noise stream is reseeded per session (the crops need no reseeding: see DIV2KCrops).
        torch.manual_seed(SEED + iteration)
        print(f"resumed {run_dir.name} at iteration {iteration}, {elapsed_s / 3600:.2f} h "
              f"trained, LR {optimizer.param_groups[0]['lr']:.3g} (written on {ckpt['gpu_name']})")

    saved = {r for r in ("B", "T", "end") if (run_dir / f"{r}.pth.tar").exists()}

    def finished() -> bool:
        return {"B", "T"} <= saved if phase == "first" else "end" in saved

    if finished():
        print(f"{run_dir.name}: phase {phase!r} already finished")
        return run_dir
    if B is not None and iteration > B and "B" not in saved:
        print(f"warning: iteration {iteration} is past B={B} but B.pth.tar is missing; "
              f"it will only be written if the run converges")

    T_s = T_hours * 3600 if T_hours is not None else math.inf
    stop_s = stop_after_hours * 3600 if stop_after_hours is not None else math.inf
    watch = Stopwatch(device, elapsed_s)

    def save(reading: Reading) -> None:
        """Write <reading>.pth.tar with the current state, and for B, T and end also
        <reading>_weights.pth.tar without the optimizer and scheduler states (for evaluation).
        Call with the stopwatch stopped."""
        weights = _weights(model, variant, lmbda, iteration, reading, gpu_name, watch.total)
        if reading != "latest":
            # Written first: a full checkpoint on disk then always has its weights file too.
            _save_atomic(weights, run_dir / f"{reading}_weights.pth.tar")
        ckpt: Checkpoint = {
            **weights,
            "optimizer": optimizer.state_dict(), "aux_optimizer": aux_optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        _save_atomic(ckpt, run_dir / f"{reading}.pth.tar")
        if reading != "latest":
            saved.add(reading)
            print(f"  saved {reading}.pth.tar and {reading}_weights.pth.tar at iteration "
                  f"{iteration}, {watch.total / 3600:.3f} h")

    def save_final() -> None:
        """Converged or capped: write end, plus B and T if they are still missing."""
        # With B=None, B mirrors T, so it is wanted whenever T is.
        for reading, wanted in (("B", B is not None or T_hours is not None),
                                ("T", T_hours is not None)):
            if wanted and reading not in saved:
                save(reading)  # type: ignore[arg-type]
        save("end")
        save("latest")

    val = _load_val(device)
    log_path = run_dir / "log.csv"
    sums = torch.zeros(4, device=device)  # running [loss, bpp, mse, aux] since the last log
    interval_it, interval_s = iteration, elapsed_s

    model.train()
    N, M, decoder = VARIANTS[variant]
    print(f"training {run_dir.name} (variant {variant}: N={N}, M={M}, {decoder} decoder) on "
          f"{device} ({gpu_name}), phase {phase!r}, B={B}, T={T_hours} h, "
          f"{workers} data workers")
    for batch in _make_loader(iteration, workers):
        watch.start()  # no-op while running; restarts after each pause
        x = _to_model_input(batch, device)
        sums += _train_step(model, criterion, optimizer, aux_optimizer, x)
        iteration += 1

        # Equal-iteration and equal-time checkpoints.
        if iteration == B and "B" not in saved:
            watch.stop()
            save("B")
        if "T" not in saved and watch.elapsed() >= T_s:
            watch.stop()
            save("T")
            if B is None:
                save("B")  # this run's B is its T (W128)

        # Validation, LR schedule, log row and latest, every VAL_EVERY iterations.
        converged = False
        if iteration % VAL_EVERY == 0 or iteration >= MAX_ITERATIONS:
            watch.stop()  # waits for the GPU, so the interval's time is exact
            clock, util = _gpu_stats(device)
            n = iteration - interval_it
            train_avg = (sums / max(n, 1)).tolist()
            v = _validate(model, lmbda, val)
            converged = _schedule_step(scheduler, optimizer, v["loss"])
            row = {"iteration": iteration, "elapsed_s": round(watch.total, 1),
                   "wall_s": round(time.perf_counter() - wall_start, 1),
                   "lr": optimizer.param_groups[0]["lr"],
                   "it_per_s": n / max(watch.total - interval_s, 1e-9),
                   "train_loss": train_avg[0], "train_bpp": train_avg[1],
                   "train_mse": train_avg[2], "aux_loss": train_avg[3],
                   "val_loss": v["loss"], "val_bpp": v["bpp"], "val_mse": v["mse"],
                   "val_psnr": v["psnr"], "gpu_name": gpu_name,
                   "gpu_clock_mhz": clock, "gpu_util_pct": util}
            _append_log(log_path, row)
            print(f"it {iteration:>7} | {watch.total / 3600:6.2f} h | {row['it_per_s']:6.2f} it/s"
                  f" | val loss {v['loss']:.4f} bpp {v['bpp']:.4f} PSNR {v['psnr']:.2f} dB"
                  f" | lr {row['lr']:.2g} | {clock:.0f} MHz {util:.0f}%")
            save("latest")
            sums.zero_()
            interval_it, interval_s = iteration, watch.total

        if converged or iteration >= MAX_ITERATIONS:
            watch.stop()
            print(f"{run_dir.name}: {'converged' if converged else 'iteration cap'} "
                  f"at iteration {iteration}")
            save_final()
            return run_dir
        if finished():
            watch.stop()
            save("latest")  # so phase="converge" can continue from here
            print(f"{run_dir.name}: first pass done (B and T saved)")
            return run_dir
        if time.perf_counter() - wall_start >= stop_s:
            watch.stop()
            save("latest")
            print(f"{run_dir.name}: stop_after_hours reached at iteration {iteration}; "
                  f"resume with resume=True")
            return run_dir
    return run_dir  # not reached: the loader ends at MAX_ITERATIONS, handled above


def time_throughput(variant: str, lmbda: float = 0.0067, minutes: float = 30, gpu: int = 0,
                    num_workers: int | None = None) -> float:
    """Measure training speed for the Week-4 timing.

    Trains like train() but without validation or checkpoints, ignores the first
    2 minutes as warm-up, and measures over the rest. Also prints the GPU's mean SM clock
    and utilization, sampled every 30 s after the warm-up. Sampling time is excluded from
    the measurement, as train() excludes it from elapsed_s.

    Args:
        variant: A key of common.VARIANTS.
        lmbda: Rate-distortion weight. Speed barely depends on it; keep the default.
        minutes: Total measuring time, warm-up included.
        gpu: Which GPU to time. To time two GPUs at once, use time_throughput_parallel().
        num_workers: Data-loading processes; default default_workers().

    Returns:
        Training iterations per second (r_w).

    Raises:
        RuntimeError: The GPU is not common.TRAIN_GPU.
        ValueError: variant is not in common.VARIANTS, minutes does not exceed the 2-minute
            warm-up, or no GPU number `gpu`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, got {variant!r}")
    if minutes * 60 <= WARMUP_S:
        raise ValueError(f"minutes must exceed the {WARMUP_S / 60:g}-minute warm-up")
    device = _train_device(gpu)
    workers = default_workers() if num_workers is None else num_workers
    seed_everything(SEED)
    model, optimizer, aux_optimizer = _build(variant, device)
    criterion = RateDistortionLoss(lmbda=lmbda)
    model.train()

    start: float | None = None
    warm_t: float | None = None
    warm_it = iteration = 0
    next_sample = math.inf
    sampling_s = 0.0  # time spent in _gpu_stats(), excluded from the measurement
    clocks: list[float] = []
    utils: list[float] = []
    for batch in _make_loader(0, workers):
        now = time.perf_counter()
        if start is None:
            start = now  # clock starts when the first batch arrives (workers are up)
        _train_step(model, criterion, optimizer, aux_optimizer, _to_model_input(batch, device))
        iteration += 1
        if warm_t is None and now - start >= WARMUP_S:
            torch.cuda.synchronize(device)
            warm_t, warm_it = time.perf_counter(), iteration
            next_sample = warm_t + 30
        elif warm_t is not None and now >= next_sample:
            # Let the GPU finish its queued work first, so the GPU is idle for exactly the
            # excluded time, as when train() pauses its stopwatch.
            torch.cuda.synchronize(device)
            t = time.perf_counter()
            clock, util = _gpu_stats(device)
            sampling_s += time.perf_counter() - t
            clocks.append(clock)
            utils.append(util)
            next_sample = now + 30
        if now - start >= minutes * 60:
            break
    torch.cuda.synchronize(device)
    if warm_t is None:  # cannot happen: the loop runs past the warm-up before it stops
        raise RuntimeError("timing stopped before the warm-up ended")
    r_w = (iteration - warm_it) / (time.perf_counter() - warm_t - sampling_s)
    clock = float(np.nanmean(clocks)) if clocks else math.nan
    util = float(np.nanmean(utils)) if utils else math.nan
    print(f"{variant} on {device} ({torch.cuda.get_device_name(device)}), {workers} data "
          f"workers: {r_w:.3f} it/s over {iteration - warm_it} iterations | mean SM clock "
          f"{clock:.0f} MHz, mean utilization {util:.0f}% ({len(clocks)} samples)")
    return r_w


# --- several GPUs at once --------------------------------------------------------------------
def _run_parallel(arg_lists: Sequence[list[str]], gpus: Sequence[int]) -> list[list[str]]:
    """Run `python train.py <args> --gpus <gpu>` once per GPU, all at the same time.

    Each child gets default_workers(len(gpus)) data workers. Their output is printed as it
    comes, each line prefixed with [gpuN]. Blocks until every child has finished; if this
    process is interrupted, the children are stopped too.

    Returns:
        Each child's output lines, in the order of `gpus`.

    Raises:
        ValueError: arg_lists and gpus differ in length, or a GPU is listed twice.
        RuntimeError: A child exited with an error (the others are still waited for).
    """
    if len(arg_lists) != len(gpus):
        raise ValueError(f"{len(arg_lists)} jobs for {len(gpus)} GPUs; give one per GPU")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"each job needs its own GPU, got {list(gpus)}")
    workers = default_workers(len(gpus))
    script = str(Path(__file__).resolve())
    procs: list[subprocess.Popen[str]] = []
    outputs: list[list[str]] = [[] for _ in gpus]

    def relay(k: int) -> None:
        """Copy child k's output to ours, line by line, and keep it."""
        stdout = procs[k].stdout
        assert stdout is not None  # set by stdout=PIPE
        for line in stdout:
            outputs[k].append(line.rstrip("\n"))
            print(f"[gpu{gpus[k]}] {line}", end="", flush=True)

    try:
        for args, gpu in zip(arg_lists, gpus):
            # -u: unbuffered, so lines arrive as they are printed. The children inherit
            # os.environ, including DATA_DIR and RUNS_DIR.
            cmd = [sys.executable, "-u", script, *args, "--gpus", str(gpu),
                   "--workers", str(workers)]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True))
        threads = [threading.Thread(target=relay, args=(k,)) for k in range(len(procs))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        codes = [p.wait() for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:  # still running: we were interrupted
                p.terminate()
    failed = [gpu for gpu, code in zip(gpus, codes) if code != 0]
    if failed:
        raise RuntimeError(f"the job(s) on GPU(s) {failed} failed; see their output above")
    return outputs


def train_parallel(variant: str, lmbdas: Sequence[float], gpus: Sequence[int] = (0, 1),
                   B: int | None = None, T_hours: float | None = None,
                   phase: Literal["first", "converge"] = "first", resume: bool = False,
                   stop_after_hours: float | None = None) -> list[Path]:
    """Train several runs of one variant at once, one lambda per GPU, each in its own process.

        train_parallel("w64", [0.0018, 0.0035], B=103924, T_hours=4, stop_after_hours=8.9)

    Pairing runs of the same variant means both share the CPUs the same way, so every run of
    a variant trains under the same conditions. Time the variant with
    time_throughput_parallel() on the same GPUs, so B and T match those conditions. The other
    arguments are as in train() and apply to every run.

    Returns:
        The run folders, in the order of lmbdas.

    Raises:
        ValueError: lmbdas and gpus differ in length, or a GPU is listed twice.
        RuntimeError: A run failed (its error is in the printed output).
    """
    common_args = ["--variant", variant, "--phase", phase]
    if B is not None:
        common_args += ["--B", str(B)]
    if T_hours is not None:
        common_args += ["--T-hours", repr(T_hours)]  # repr: every digit of the float
    if resume:
        common_args.append("--resume")
    if stop_after_hours is not None:
        common_args += ["--stop-after-hours", repr(stop_after_hours)]
    _run_parallel([common_args + ["--lmbda", repr(l)] for l in lmbdas], gpus)
    return [RUNS_DIR / run_name(variant, l) for l in lmbdas]


def time_throughput_parallel(variant: str, gpus: Sequence[int] = (0, 1), lmbda: float = 0.0067,
                             minutes: float = 30) -> list[float]:
    """time_throughput() on several GPUs at the same time, one process each.

    Measures r_w under the conditions of train_parallel() on the same GPUs.

    Returns:
        r_w of each GPU, in the order of gpus. Use their mean as the variant's r_w.

    Raises:
        ValueError: A GPU is listed twice.
        RuntimeError: A timing run failed.
    """
    args = ["--variant", variant, "--lmbda", repr(lmbda), "--time-minutes", repr(minutes)]
    outputs = _run_parallel([args for _ in gpus], gpus)
    return [float(next(line for line in reversed(out) if line.startswith(TIMING_PREFIX))
                  [len(TIMING_PREFIX):]) for out in outputs]


def b_from_w128(runs_dir: Path | None = None, lmbdas: Sequence[float] = LAMBDAS) -> int:
    """B for the other variants: the mean iteration at which the W128 runs reached T.

    B is defined as the iterations W128 completes in T hours (B = r_128 * T). Training W128
    first without B measures exactly that, under the real training conditions, so no separate
    timing run is needed. The mean over the lambdas evens out their small speed differences.
    For the first-pass W128 runs it is 103,924, which the notebook uses for the new variants.

    Args:
        runs_dir: Folder holding the runs; default common.RUNS_DIR.
        lmbdas: The W128 runs to average over; default all four.

    Returns:
        B, in iterations.

    Raises:
        FileNotFoundError: A W128 run has no T checkpoint yet.
    """
    runs_dir = RUNS_DIR if runs_dir is None else Path(runs_dir)
    iterations: list[int] = []
    for lmbda in lmbdas:
        path = runs_dir / run_name(B_VARIANT, lmbda) / "T_weights.pth.tar"
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist; train every {B_VARIANT} run "
                                    f"to T before the other variants")
        iterations.append(torch.load(path, map_location="cpu", weights_only=True)["iteration"])
    return round(sum(iterations) / len(iterations))


def budget(H_hours: float, r_128: float, gpus: int = 1, overhead_hours: float = 3.0,
           runs: int = 3 * len(LAMBDAS)) -> tuple[float, int]:
    """Compute the per-run training budget of the M2 first pass.

        T = (H - overhead) / ceil(runs / gpus),   B = r_128 * T

    The M2 quota covers only the first pass; convergence (M3) has its own quota. Every run
    trains for T hours: narrower widths reach B before T, and W128 reaches B at T. With two
    GPUs, two runs train at once, so the runs take half as many slots of T hours.

    Args:
        H_hours: Kaggle GPU quota hours for M2, e.g. 30.
        r_128: W128's throughput in iterations per second, timed with the same number of GPUs
            as the runs will use (time_throughput() or time_throughput_parallel()).
        gpus: GPUs training at once, 1 or 2.
        overhead_hours: Quota used for anything but training time: the timing runs, session
            start-up (installing packages), validation, checkpoints and a safety margin.
        runs: Number of runs; default the 12 of the MVP (w32, w64, w128 x 4 lambdas).

    Returns:
        (T_hours, B): training hours per run, and the number of iterations W128 completes in
        that time. Example: budget(30, 8.5) == (2.25, 68850);
        budget(30, 8.5, gpus=2) == (4.5, 137700).

    Raises:
        ValueError: r_128 or gpus is not positive, or the overhead leaves no time to train.
    """
    if r_128 <= 0 or gpus <= 0:
        raise ValueError("r_128 and gpus must be positive")
    if H_hours <= overhead_hours:
        raise ValueError(f"H_hours={H_hours} leaves no time after {overhead_hours} h overhead")
    slots = math.ceil(runs / gpus)  # rounds of runs trained one after another
    T_hours = (H_hours - overhead_hours) / slots
    return T_hours, round(r_128 * T_hours * 3600)  # it/s * seconds; 3600 s per hour


def main() -> None:
    """Command line: timing mode with --time-minutes, otherwise training.

    One GPU runs in this process. Several GPUs (--gpus 0 1) start one child process per GPU,
    via train_parallel() or time_throughput_parallel(), which call this again with one GPU.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))  # common.VARIANTS
    p.add_argument("--lmbda", type=float, nargs="+", required=True,  # nargs="+": one or more
                   help="one per GPU when training; one when timing")
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="e.g. 0 1 on GPU T4 x2")
    p.add_argument("--workers", type=int, help="data workers per run (default: automatic)")
    p.add_argument("--B", type=int, help="iterations for the B checkpoint")
    p.add_argument("--T-hours", type=float, help="training hours for the T checkpoint")
    p.add_argument("--phase", choices=["first", "converge"], default="first")
    p.add_argument("--resume", action="store_true")  # flag: True when given, False otherwise
    p.add_argument("--stop-after-hours", type=float, help="Kaggle session limit")
    p.add_argument("--time-minutes", type=float, help="timing mode: measure it/s only")
    args = p.parse_args()  # dashes become underscores: --T-hours -> args.T_hours
    if args.time_minutes:  # timing mode replaces training
        if len(args.lmbda) != 1:
            p.error("timing takes one --lmbda")
        if len(args.gpus) == 1:
            r = time_throughput(args.variant, args.lmbda[0], args.time_minutes, args.gpus[0],
                                args.workers)
            print(f"{TIMING_PREFIX}{r!r}")  # read back by time_throughput_parallel()
        else:
            rs = time_throughput_parallel(args.variant, args.gpus, args.lmbda[0],
                                          args.time_minutes)
            print(f"{args.variant}: {', '.join(f'{r:.3f}' for r in rs)} it/s; "
                  f"mean r_w = {sum(rs) / len(rs):.3f} it/s")
    elif len(args.gpus) == 1:
        if len(args.lmbda) != 1:
            p.error("one GPU trains one --lmbda; give --gpus 0 1 for two")
        train(args.variant, args.lmbda[0], args.B, args.T_hours, args.phase, args.resume,
              args.stop_after_hours, args.gpus[0], args.workers)
    else:
        if len(args.lmbda) != len(args.gpus):
            p.error(f"give one --lmbda per GPU: {len(args.lmbda)} for {len(args.gpus)} GPUs")
        train_parallel(args.variant, args.lmbda, args.gpus, args.B, args.T_hours, args.phase,
                       args.resume, args.stop_after_hours)


if __name__ == "__main__":
    main()
