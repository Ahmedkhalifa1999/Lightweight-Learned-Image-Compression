"""Rate-distortion plots for the report. OWNER: Moatsm.

    python plots.py --dataset kodak
    python plots.py --dataset tecnick

For each comparison group (bdrate.GROUPS), metric (PSNR, MS-SSIM dB) and reading (B, T), one
figure with bpp on the x axis, saved as PDF in results/figures/<dataset>_<group>_<metric>_<reading>.pdf:
    width:    jpeg, bmshj2018, w32, w64, w96, w128
    ablation: jpeg, bmshj2018, w64, w64m48, w64m192, t64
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
from bdrate import GROUPS, load_curves  # noqa: E402

READINGS: tuple[str, ...] = ("B", "T")
METRIC_LABELS: dict[str, str] = {"psnr": "PSNR [dB]", "msssim_db": "MS-SSIM [dB]"}
# One color, marker and legend label per variant, the same in every figure (report_results.py
# uses them too).
COLORS: dict[str, str] = {"w32": "tab:blue", "w64": "tab:orange", "w96": "tab:pink",
                          "w128": "tab:green", "w64m48": "tab:red", "w64m192": "tab:purple",
                          "t64": "tab:cyan"}
MARKERS: dict[str, str] = {"w32": "o", "w64": "^", "w96": "v", "w128": "D",
                           "w64m48": "<", "w64m192": ">", "t64": "P"}
LABELS: dict[str, str] = {"w32": "W32", "w64": "W64", "w96": "W96", "w128": "W128",
                          "w64m48": "W64-M48", "w64m192": "W64-M192", "t64": "T64"}
# Names in the figure titles (report_results.py uses DATASET_NAMES too).
DATASET_NAMES: dict[str, str] = {"kodak": "Kodak", "tecnick": "Tecnick"}
GROUP_NAMES: dict[str, str] = {"width": "width sweep", "ablation": "ablation around W64"}
# Curves drawn in every figure, before the group's variants: (curve name, label, style).
BASELINES: tuple[tuple[str, str, dict], ...] = (
    ("jpeg", "JPEG 4:2:0", {"color": "black", "marker": ".", "linestyle": "--"}),
    ("bmshj2018", "bmshj2018 (pretrained)", {"color": "gray", "marker": "s"}),
)
# The x axis ends this factor beyond the highest bpp of the learned curves. JPEG's sweep runs
# to several bpp (quality 95); plotted in full, it squeezes the learned curves into a corner.
X_MARGIN = 1.25


def plot_rd(dataset: str = "kodak", out_dir: str | Path | None = None) -> list[Path]:
    """Draw the RD curves for the report from the per-image CSVs.

    Averages bpp and quality over images per model_id (as bdrate.py does) and makes one
    figure per comparison group (bdrate.GROUPS: width sweep, ablation), metric (PSNR,
    MS-SSIM dB) and reading (B, T), with jpeg, bmshj2018 and the group's variants, and bpp
    on the x axis. Existing files are overwritten. Curves without results are left out of a
    figure; a figure with none of its group's variants for its reading is not written. The
    axes cover the learned curves (ours and bmshj2018) with a margin; JPEG points beyond that
    are cut off.

    Args:
        dataset: Name of the results folder, e.g. "kodak" or "tecnick".
        out_dir: Folder for the PDFs, created if needed. Default: results/figures/.

    Returns:
        Paths of the PDFs written, e.g. out_dir/tecnick_ablation_psnr_T.pdf.

    Raises:
        FileNotFoundError: results/<dataset>/ has no CSVs.
    """
    curves = load_curves(dataset)
    out = Path(out_dir) if out_dir is not None else Path(common.RESULTS_DIR) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for group, (_, variants) in GROUPS.items():
        for reading in READINGS:
            if not any(f"{v}_{reading}" in curves for v in variants):
                continue
            entries = list(BASELINES) + [
                (f"{v}_{reading}", f"{LABELS[v]} ({reading})",
                 {"color": COLORS[v], "marker": MARKERS[v]}) for v in variants]
            for metric, ylabel in METRIC_LABELS.items():
                fig, ax = plt.subplots(figsize=(5, 4))
                shown = [(name, label, style, curves[name])
                         for name, label, style in entries if curves.get(name)]
                x_max = X_MARGIN * max(p["bpp"] for name, _, _, pts in shown if name != "jpeg"
                                       for p in pts)
                ys = [p[metric] for _, _, _, pts in shown for p in pts if p["bpp"] <= x_max]
                y_pad = 0.05 * (max(ys) - min(ys))
                for _, label, style, pts in shown:
                    ax.plot([p["bpp"] for p in pts], [p[metric] for p in pts], label=label,
                            markersize=4, linewidth=1.2, **style)
                ax.set_xlim(0, x_max)
                ax.set_ylim(min(ys) - y_pad, max(ys) + y_pad)
                ax.set_xlabel("bpp")
                ax.set_ylabel(ylabel)
                ax.set_title(f"{DATASET_NAMES.get(dataset, dataset)}: "
                             f"{GROUP_NAMES.get(group, group)}, after {reading}")
                ax.grid(True, alpha=0.3)
                # Below the axes: inside, it would hide part of Tecnick's JPEG curve.
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3,
                          fontsize="small", frameon=False)
                fig.tight_layout()
                path = out / f"{dataset}_{group}_{metric}_{reading}.pdf"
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
