"""Rate-distortion plots for the report. OWNER: Moatsm.

    python plots.py --dataset kodak

One figure per metric (PSNR, MS-SSIM dB) and reading (B, T): curves jpeg, bmshj2018,
w32, w64, w128; bpp on the x axis. Saved as PDF in results/figures/.
"""
import argparse

from common import RESULTS_DIR


def plot_rd(dataset="kodak", out_dir=RESULTS_DIR / "figures"):
    """Make the RD figures from results/<dataset>/*.csv; returns the saved PDF paths."""
    raise NotImplementedError("Moatsm")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    args = p.parse_args()
    for path in plot_rd(args.dataset):
        print(path)


if __name__ == "__main__":
    main()
