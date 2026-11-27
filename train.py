"""Train one ScaleHyperprior run. OWNER: Ahmed.
Start from CompressAI's examples/train.py.

    python train.py --width 64 --lmbda 0.0035 --B 216000 --T-hours 12 [--resume]
    python train.py --width 64 --lmbda 0.0067 --time-minutes 30        # Week-4 timing

Training (M1): Adam 1e-4, batch 8, random 256x256 crops from the DIV2K memmap (seed 0, no
flips), loss = lambda * 255^2 * MSE + bpp. Aux loss: separate Adam at 1e-3; clip grad norm 1.0.

Every 5,000 iterations, validate on the 100 crops in eval mode (rate from likelihoods) and log
val loss, bpp, PSNR, iteration, elapsed_s, lr, it/s, GPU clock. Save runs/<run>/latest.pth.tar.

LR schedule (M1): halve the LR when val loss hasn't improved by >= 0.1% for 5 validations.
Converged: this happens again after the 3rd halving. Cap: 1e6 iterations.

Checkpoints (keys in common.py):
  B    when iteration == --B
  T    when elapsed_s >= --T-hours (elapsed_s excludes validation and checkpoint writing)
  end  converged or cap (--phase converge, M3)
  If training converges before B or T, the final state is also saved as that checkpoint.
First pass (M2) stops once both B and T exist.

Kaggle: refuse to run unless the GPU is TRAIN_GPU. --stop-after-hours saves latest and exits
before the session limit. --resume continues from latest, elapsed_s included.

--time-minutes: train with no validation or checkpoints, discard the first 2 minutes, print
iterations per second (r_w). Then T = H / 56 and B = r_128 * T.
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal


def train(width: int, lmbda: float, B: int | None = None, T_hours: float | None = None,
          phase: Literal["first", "converge"] = "first", resume: bool = False,
          stop_after_hours: float | None = None) -> Path:
    """Train one run, or continue it, writing checkpoints to RUNS_DIR/<run_name>/.

    Call it once per Kaggle session with resume=True from the second session on:

        train(64, 0.0035, B=216000, T_hours=12, resume=True, stop_after_hours=11.5)

    Behavior (details in the module docstring):
        Validates every 5,000 iterations and saves latest.pth.tar.
        Saves B.pth.tar at iteration B and T.pth.tar once training time reaches T_hours.
        phase="first" returns once both exist; phase="converge" continues until the
        stopping rule or 1e6 iterations, then saves end.pth.tar.
        If stop_after_hours of wall-clock time pass first, saves latest.pth.tar and returns;
        calling again with resume=True continues where it stopped.

    Args:
        width: 32, 64 or 128 (see common.WIDTHS for N and M).
        lmbda: Rate-distortion weight, one of common.LAMBDAS.
        B: Iteration of the equal-iteration checkpoint. Required for phase="first".
        T_hours: Training time of the equal-time checkpoint, excluding validation and
            checkpoint writing. Required for phase="first".
        phase: "first" for the M2 first pass, "converge" to train on toward convergence (M3).
        resume: Continue from latest.pth.tar (weights, optimizers, schedule, elapsed time).
        stop_after_hours: Wall-clock limit for this call, e.g. just under a Kaggle session.

    Returns:
        The run folder, RUNS_DIR/<run_name>.

    Raises:
        RuntimeError: The GPU is not common.TRAIN_GPU.
        ValueError: phase="first" without B and T_hours.
        FileNotFoundError: resume=True but there is no latest.pth.tar.
    """
    raise NotImplementedError("Ahmed")


def time_throughput(width: int, lmbda: float = 0.0067, minutes: float = 30) -> float:
    """Measure training speed for the Week-4 timing.

    Trains like train() but without validation or checkpoints, ignores the first
    2 minutes as warm-up, and measures over the rest.

    Args:
        width: 32, 64 or 128.
        lmbda: Rate-distortion weight. Speed barely depends on it; keep the default.
        minutes: Total measuring time, warm-up included.

    Returns:
        Training iterations per second (r_w).

    Raises:
        RuntimeError: The GPU is not common.TRAIN_GPU.
    """
    raise NotImplementedError("Ahmed")


def budget(H_hours: float, r_128: float) -> tuple[float, int]:
    """Compute the per-run training budget from M1: T = H / 56 and B = r_128 * T.

    Args:
        H_hours: GPU hours available for training until the end of Week 8.
        r_128: W128's throughput from time_throughput(), in iterations per second.

    Returns:
        (T_hours, B): training hours per run, and the number of iterations W128 completes in
        that time. Example: budget(672, 5.0) == (12.0, 216000).

    Raises:
        ValueError: H_hours or r_128 is not positive.
    """
    if H_hours <= 0 or r_128 <= 0:
        raise ValueError("H_hours and r_128 must be positive")
    # 56 = 2 * 28: M1 gives half of H to a first pass over all 28 planned runs.
    T_hours = H_hours / 56
    return T_hours, round(r_128 * T_hours * 3600)  # it/s * seconds; 3600 s per hour


def main() -> None:
    """Command line: timing mode with --time-minutes, otherwise train()."""
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, required=True, choices=[32, 64, 128])  # common.WIDTHS
    p.add_argument("--lmbda", type=float, required=True)
    p.add_argument("--B", type=int, help="iterations for the B checkpoint")
    p.add_argument("--T-hours", type=float, help="training hours for the T checkpoint")
    p.add_argument("--phase", choices=["first", "converge"], default="first")
    p.add_argument("--resume", action="store_true")  # flag: True when given, False otherwise
    p.add_argument("--stop-after-hours", type=float, help="Kaggle session limit")
    p.add_argument("--time-minutes", type=float, help="timing mode: measure it/s only")
    args = p.parse_args()  # dashes become underscores: --T-hours -> args.T_hours
    if args.time_minutes:  # timing mode replaces training
        print(f"{time_throughput(args.width, args.lmbda, args.time_minutes):.3f} it/s")
    else:
        train(args.width, args.lmbda, args.B, args.T_hours, args.phase, args.resume,
              args.stop_after_hours)


if __name__ == "__main__":
    main()
