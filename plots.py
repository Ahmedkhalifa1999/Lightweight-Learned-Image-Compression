"""Rate-distortion plots for the report. OWNER: Moatsm.

    python plots.py --dataset kodak

One figure per metric (PSNR, MS-SSIM dB) and reading (B, T): curves jpeg, bmshj2018,
w32, w64, w128; bpp on the x axis. Saved as PDF in results/figures/.
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
from pathlib import Path

from common import RESULTS_DIR


def plot_rd(dataset: str = "kodak", out_dir: str | Path = RESULTS_DIR / "figures") -> list[Path]:
    """Draw the RD curves for the report from the per-image CSVs.

    Averages bpp and quality over images per model_id (as bdrate.py does) and makes one
    figure per metric (PSNR, MS-SSIM dB) and reading (B, T), with the curves jpeg,
    bmshj2018, w32, w64 and w128 and bpp on the x axis. Existing files are overwritten.

    Args:
        dataset: Name of the results folder, e.g. "kodak".
        out_dir: Folder for the PDFs, created if needed.

    Returns:
        Paths of the PDFs written, e.g. out_dir/kodak_psnr_B.pdf.

    Raises:
        FileNotFoundError: results/<dataset>/ has no CSVs.
    """
    raise NotImplementedError("Moatsm")


def main() -> None:
    """Command line: run plot_rd() and print the paths written."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    args = p.parse_args()
    for path in plot_rd(args.dataset):
        print(path)


if __name__ == "__main__":
    main()
