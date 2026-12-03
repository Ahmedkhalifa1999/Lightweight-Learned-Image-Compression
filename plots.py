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

import matplotlib

matplotlib.use("Agg")  # write files only; no display needed (e.g. on Kaggle or a server)
import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402
from bdrate import load_curves  # noqa: E402

READINGS: tuple[str, ...] = ("B", "T")
METRIC_LABELS: dict[str, str] = {"psnr": "PSNR [dB]", "msssim_db": "MS-SSIM [dB]"}
# Curve name (with {r} for the reading) -> (legend label, matplotlib style).
CURVES: tuple[tuple[str, str, dict], ...] = (
    ("jpeg", "JPEG 4:2:0", {"color": "black", "marker": ".", "linestyle": "--"}),
    ("bmshj2018", "bmshj2018 (pretrained)", {"color": "gray", "marker": "s"}),
    ("w32_{r}", "W32", {"color": "tab:blue", "marker": "o"}),
    ("w64_{r}", "W64", {"color": "tab:orange", "marker": "^"}),
    ("w128_{r}", "W128", {"color": "tab:green", "marker": "D"}),
)
# The x axis ends this factor beyond the highest bpp of the learned curves. JPEG's sweep runs
# to several bpp (quality 95); plotted in full, it squeezes the learned curves into a corner.
X_MARGIN = 1.25


def plot_rd(dataset: str = "kodak", out_dir: str | Path | None = None) -> list[Path]:
    """Draw the RD curves for the report from the per-image CSVs.

    Averages bpp and quality over images per model_id (as bdrate.py does) and makes one
    figure per metric (PSNR, MS-SSIM dB) and reading (B, T), with the curves jpeg,
    bmshj2018, w32, w64 and w128 and bpp on the x axis. Existing files are overwritten.
    Curves without results are left out of a figure; a figure with none of w32, w64 or
    w128 for its reading is not written. The axes cover the learned curves (ours and
    bmshj2018) with a margin; JPEG points beyond that are cut off.

    Args:
        dataset: Name of the results folder, e.g. "kodak".
        out_dir: Folder for the PDFs, created if needed. Default: results/figures/.

    Returns:
        Paths of the PDFs written, e.g. out_dir/kodak_psnr_B.pdf.

    Raises:
        FileNotFoundError: results/<dataset>/ has no CSVs.
    """
    curves = load_curves(dataset)
    out = Path(out_dir) if out_dir is not None else Path(common.RESULTS_DIR) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for reading in READINGS:
        if not any(f"w{w}_{reading}" in curves for w in common.WIDTHS):
            continue
        for metric, ylabel in METRIC_LABELS.items():
            fig, ax = plt.subplots(figsize=(5, 4))
            shown = [(name, label, style, curves[name.format(r=reading)])
                     for name, label, style in CURVES if curves.get(name.format(r=reading))]
            x_max = X_MARGIN * max(p["bpp"] for name, _, _, pts in shown if name != "jpeg"
                                   for p in pts)
            ys = [p[metric] for _, _, _, pts in shown for p in pts if p["bpp"] <= x_max]
            y_pad = 0.05 * (max(ys) - min(ys))
            for name, label, style, pts in shown:
                if "{r}" in name:
                    label = f"{label} ({reading})"
                ax.plot([p["bpp"] for p in pts], [p[metric] for p in pts], label=label,
                        markersize=4, linewidth=1.2, **style)
            ax.set_xlim(0, x_max)
            ax.set_ylim(min(ys) - y_pad, max(ys) + y_pad)
            ax.set_xlabel("bpp")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{dataset}, reading {reading}")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower right", fontsize="small")
            fig.tight_layout()
            path = out / f"{dataset}_{metric}_{reading}.pdf"
            fig.savefig(path)
            plt.close(fig)
            written.append(path)
    return written


def main() -> None:
    """Command line: run plot_rd() and print the paths written."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    args = p.parse_args()
    for path in plot_rd(args.dataset):
        print(path)


if __name__ == "__main__":
    main()
