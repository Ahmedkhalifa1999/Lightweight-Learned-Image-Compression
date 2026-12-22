"""BD-rate tables from the per-image CSVs. OWNER: Moatsm.

    python bdrate.py --dataset kodak
    python bdrate.py --dataset tecnick

Average bpp and each metric over images per model_id, then group into curves (4 points each):
"jpeg", "bmshj2018", and ours as "<variant>_<reading>": "w64_B", "t64_T", "w64m48_T", ...

BD-rate (VCEG-M33): cubic fit of log(rate) vs distortion, over the overlapping range.
Tables, for PSNR and MS-SSIM dB: every curve vs jpeg; within each comparison group
(GROUPS), every variant vs the group's anchor at the same reading:
    width sweep: w32, w64, w96 vs w128;  ablation: w64m48, w64m192, t64 vs w64;
and the variants with the same latent channels M (SAME_M_PAIRS): w64m48 vs w32, w64m192 vs w128.
Each BD-rate averages over its own quality range (where the two curves overlap), printed next
to it: BD-rates over different ranges are not directly comparable (e.g. W32 reaches lower
quality than W128, so "w32_T vs jpeg" covers only the low-quality end).
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Literal, Sequence, TypedDict

import numpy as np

import common

METRICS: tuple[str, ...] = ("psnr", "msssim_db")
# Comparison group -> (anchor, the group's variants, anchor included). plots.py draws one
# figure per group.
GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "width": ("w128", ("w32", "w64", "w96", "w128")),
    "ablation": ("w64", ("w64", "w64m48", "w64m192", "t64")),
}
# Variant -> the variant it is compared against at the same reading (from GROUPS).
ANCHORS: dict[str, str] = {v: anchor for anchor, variants in GROUPS.values()
                           for v in variants if v != anchor}
# (anchor, test): variants with the same latent channels M and different filters N, compared
# at the same reading. With the ablation, they separate the effect of N from that of M.
SAME_M_PAIRS: tuple[tuple[str, str], ...] = (("w32", "w64m48"), ("w128", "w64m192"))


class Point(TypedDict):
    """One RD point: bpp and quality averaged over the images of one model_id."""

    model_id: str
    bpp: float
    psnr: float
    msssim_db: float


def _curve_name(row: dict[str, str]) -> str:
    """Curve a CSV row belongs to: "jpeg", "bmshj2018" or "<variant>_<reading>".

    Rows from CSVs written before the variants existed have no variant; they are w<width>.
    """
    family = row["family"]
    if family == "jpeg":
        return "jpeg"
    if family == "pretrained":
        return "bmshj2018"
    if family == "ours":
        variant = row.get("variant") or f"w{int(row['width'])}"
        return f"{variant}_{row['reading']}"
    raise ValueError(f"unknown family {family!r} for model_id {row['model_id']!r}")


def load_curves(dataset: str = "kodak") -> dict[str, list[Point]]:
    """Read results/<dataset>/*.csv and return the RD curves, also used by plots.py.

    bpp, PSNR and MS-SSIM dB are averaged over images per model_id; the model_ids are then
    grouped into curves ("jpeg", "bmshj2018", "w64_B", "t64_T", ...), each sorted by bpp.

    Raises:
        FileNotFoundError: results/<dataset>/ has no CSVs.
    """
    folder = Path(common.RESULTS_DIR) / dataset
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"no CSVs in {folder}")
    values: dict[str, dict[str, list[float]]] = {}
    curve_of: dict[str, str] = {}
    for f in files:
        with open(f, newline="") as fp:
            for row in csv.DictReader(fp):
                mid = row["model_id"]
                curve_of.setdefault(mid, _curve_name(row))
                acc = values.setdefault(mid, defaultdict(list))
                for key in ("bpp", *METRICS):
                    acc[key].append(float(row[key]))
    curves: dict[str, list[Point]] = defaultdict(list)
    for mid, acc in values.items():
        curves[curve_of[mid]].append({"model_id": mid,
                                      "bpp": float(np.mean(acc["bpp"])),
                                      "psnr": float(np.mean(acc["psnr"])),
                                      "msssim_db": float(np.mean(acc["msssim_db"]))})
    for pts in curves.values():
        pts.sort(key=lambda p: p["bpp"])
    return dict(sorted(curves.items()))


class BDRow(TypedDict):
    """One entry of a BD-rate table."""

    anchor: str    # curve compared against, e.g. "jpeg" or "w128_B"
    test: str      # curve being measured, e.g. "w64_B"
    metric: Literal["psnr", "msssim_db"]
    bd_rate: float  # percent; negative = test needs fewer bits than anchor
    range_lo: float  # quality range (dB, in metric) the BD-rate is averaged over
    range_hi: float


def overlap(dist_anchor: Sequence[float], dist_test: Sequence[float]) -> tuple[float, float]:
    """Quality range (lo, hi) shared by two curves, over which bd_rate() averages.

    Raises:
        ValueError: The two ranges do not overlap.
    """
    lo = max(min(dist_anchor), min(dist_test))
    hi = min(max(dist_anchor), max(dist_test))
    if not hi > lo:
        raise ValueError(f"distortion ranges do not overlap: anchor [{min(dist_anchor)}, "
                         f"{max(dist_anchor)}], test [{min(dist_test)}, {max(dist_test)}]")
    return float(lo), float(hi)


def bd_rate(rate_anchor: Sequence[float], dist_anchor: Sequence[float],
            rate_test: Sequence[float], dist_test: Sequence[float],
            rng: tuple[float, float] | None = None) -> float:
    """Average bitrate difference between two RD curves at equal quality (VCEG-M33).

    Fits log(rate) as a cubic polynomial of distortion for each curve, integrates both
    over the distortion range they share (or over rng), and converts the mean difference
    to percent.

        bd_rate(r, d, r, d) == 0.0
        bd_rate(r, d, [0.9 * x for x in r], d) == -10.0   # test uses 10% fewer bits

    Args:
        rate_anchor: Anchor curve rates in bpp, one per lambda or quality.
        dist_anchor: Anchor curve quality in dB (PSNR or MS-SSIM dB), same order.
        rate_test: Test curve rates in bpp.
        dist_test: Test curve quality in dB, same metric as dist_anchor.
        rng: Quality range (lo, hi) to average over, within the shared range; used to compare
            several BD-rates over one range. Default: the whole shared range.

    Returns:
        Bitrate change of test relative to anchor, in percent.

    Raises:
        ValueError: A curve has fewer than 4 points, the lengths of a curve's rates and
            distortions differ, the two distortion ranges do not overlap, or rng is empty
            or reaches outside the shared range (which would extrapolate a fit).
    """
    ra, da = np.asarray(rate_anchor, float), np.asarray(dist_anchor, float)
    rt, dt = np.asarray(rate_test, float), np.asarray(dist_test, float)
    for name, r, d in (("anchor", ra, da), ("test", rt, dt)):
        if len(r) != len(d):
            raise ValueError(f"{name}: {len(r)} rates but {len(d)} distortions")
        if len(r) < 4:
            raise ValueError(f"{name}: need at least 4 points for a cubic fit, got {len(r)}")
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(d)) and np.all(r > 0)):
            raise ValueError(f"{name}: rates must be positive and all values finite")
    lo, hi = overlap(da, dt)
    if rng is not None:
        if not (lo <= rng[0] < rng[1] <= hi):
            raise ValueError(f"range {rng} is empty or outside the shared range ({lo}, {hi})")
        lo, hi = rng
    pa = np.polyint(np.polyfit(da, np.log(ra), 3))
    pt = np.polyint(np.polyfit(dt, np.log(rt), 3))
    int_a = np.polyval(pa, hi) - np.polyval(pa, lo)
    int_t = np.polyval(pt, hi) - np.polyval(pt, lo)
    avg_diff = (int_t - int_a) / (hi - lo)
    return float((math.exp(avg_diff) - 1) * 100)


def bd_tables(dataset: str = "kodak") -> list[BDRow]:
    """Compute the M2 report's BD-rate tables from the per-image CSVs.

    Reads results/<dataset>/*.csv, averages bpp and quality over images per model_id,
    and groups model_ids into curves: "jpeg", "bmshj2018", "w32_B", "t64_T", ...
    Then compares, for both PSNR and MS-SSIM dB: every curve against "jpeg"; each variant
    against its group's anchor (ANCHORS) at the same reading: w32_X, w64_X and w96_X against
    w128_X, and w64m48_X, w64m192_X and t64_X against w64_X; and the pairs with the same
    latent channels (SAME_M_PAIRS): w64m48_X against w32_X, and w64m192_X against w128_X.

    Args:
        dataset: Name of the results folder, e.g. "kodak" or "tecnick".

    Returns:
        One BDRow per (anchor, test, metric), with the quality range it covers.

    Raises:
        FileNotFoundError: results/<dataset>/ has no CSVs.
    """
    curves = load_curves(dataset)
    pairs: list[tuple[str, str]] = []
    if "jpeg" in curves:
        pairs += [("jpeg", name) for name in curves if name != "jpeg"]
    same_m = {test: anchor for anchor, test in SAME_M_PAIRS}
    for name in curves:
        variant, _, reading = name.partition("_")
        for anchors in (ANCHORS, same_m):
            anchor = f"{anchors[variant]}_{reading}" if variant in anchors else None
            if anchor in curves:
                pairs.append((anchor, name))
    rows: list[BDRow] = []
    for metric in METRICS:
        for anchor, test in pairs:
            a, t = curves[anchor], curves[test]
            da, dt = [p[metric] for p in a], [p[metric] for p in t]
            value = bd_rate([p["bpp"] for p in a], da, [p["bpp"] for p in t], dt)
            lo, hi = overlap(da, dt)
            rows.append({"anchor": anchor, "test": test, "metric": metric,  # type: ignore[typeddict-item]
                         "bd_rate": value, "range_lo": lo, "range_hi": hi})
    return rows


def main() -> None:
    """Command line: print bd_tables() one row per line."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    args = p.parse_args()
    for row in bd_tables(args.dataset):
        print(f"{row['metric']:<10} {row['test']:<10} vs {row['anchor']:<10} "
              f"{row['bd_rate']:+8.2f} %   over {row['range_lo']:.2f}-{row['range_hi']:.2f} dB")


if __name__ == "__main__":
    main()
