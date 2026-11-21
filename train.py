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
import argparse


def train(width, lmbda, B=None, T_hours=None, phase="first", resume=False,
          stop_after_hours=None):
    """Train (or resume) one run; checkpoints go to RUNS_DIR/<run_name>/. Returns that directory."""
    raise NotImplementedError("Ahmed")


def time_throughput(width, lmbda=0.0067, minutes=30):
    """Week-4 timing: train with no validation or checkpoints and return iterations per second."""
    raise NotImplementedError("Ahmed")


def budget(H_hours, r_128):
    """(T_hours, B) from H and W128's throughput: T = H / 56, B = r_128 * T."""
    T_hours = H_hours / 56
    return T_hours, round(r_128 * T_hours * 3600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, required=True, choices=[32, 64, 128])
    p.add_argument("--lmbda", type=float, required=True)
    p.add_argument("--B", type=int, help="iterations for the B checkpoint")
    p.add_argument("--T-hours", type=float, help="training hours for the T checkpoint")
    p.add_argument("--phase", choices=["first", "converge"], default="first")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-hours", type=float, help="Kaggle session limit")
    p.add_argument("--time-minutes", type=float, help="timing mode: measure it/s only")
    args = p.parse_args()
    if args.time_minutes:
        print(f"{time_throughput(args.width, args.lmbda, args.time_minutes):.3f} it/s")
    else:
        train(args.width, args.lmbda, args.B, args.T_hours, args.phase, args.resume,
              args.stop_after_hours)


if __name__ == "__main__":
    main()
