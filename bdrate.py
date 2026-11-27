"""BD-rate tables from the per-image CSVs. OWNER: Moatsm.

    python bdrate.py --dataset kodak

Average bpp and each metric over images per model_id, then group into curves (4 points each):
"jpeg", "bmshj2018", and ours as "w64_B", "w64_T", ...

BD-rate (VCEG-M33): cubic fit of log(rate) vs distortion, over the overlapping range.
Tables, for PSNR and MS-SSIM dB: every curve vs jpeg; w32_X and w64_X vs w128_X (same reading).
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
from typing import Literal, Sequence, TypedDict


class BDRow(TypedDict):
    """One entry of a BD-rate table."""

    anchor: str    # curve compared against, e.g. "jpeg" or "w128_B"
    test: str      # curve being measured, e.g. "w64_B"
    metric: Literal["psnr", "msssim_db"]
    bd_rate: float  # percent; negative = test needs fewer bits than anchor


def bd_rate(rate_anchor: Sequence[float], dist_anchor: Sequence[float],
            rate_test: Sequence[float], dist_test: Sequence[float]) -> float:
    """Average bitrate difference between two RD curves at equal quality (VCEG-M33).

    Fits log(rate) as a cubic polynomial of distortion for each curve, integrates both
    over the distortion range they share, and converts the mean difference to percent.

        bd_rate(r, d, r, d) == 0.0
        bd_rate(r, d, [0.9 * x for x in r], d) == -10.0   # test uses 10% fewer bits

    Args:
        rate_anchor: Anchor curve rates in bpp, one per lambda or quality.
        dist_anchor: Anchor curve quality in dB (PSNR or MS-SSIM dB), same order.
        rate_test: Test curve rates in bpp.
        dist_test: Test curve quality in dB, same metric as dist_anchor.

    Returns:
        Bitrate change of test relative to anchor, in percent.

    Raises:
        ValueError: A curve has fewer than 4 points, the lengths of a curve's rates and
            distortions differ, or the two distortion ranges do not overlap.
    """
    raise NotImplementedError("Moatsm")


def bd_tables(dataset: str = "kodak") -> list[BDRow]:
    """Compute the M2 report's BD-rate tables from the per-image CSVs.

    Reads results/<dataset>/*.csv, averages bpp and quality over images per model_id,
    and groups model_ids into curves: "jpeg", "bmshj2018", "w32_B", "w64_T", ...
    Then compares, for both PSNR and MS-SSIM dB: every curve against "jpeg", and
    w32_X and w64_X against w128_X at the same reading X.

    Args:
        dataset: Name of the results folder, e.g. "kodak".

    Returns:
        One BDRow per (anchor, test, metric).

    Raises:
        FileNotFoundError: results/<dataset>/ has no CSVs.
    """
    raise NotImplementedError("Moatsm")


def main() -> None:
    """Command line: print bd_tables() one row per line."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    args = p.parse_args()
    for row in bd_tables(args.dataset):
        print(row)


if __name__ == "__main__":
    main()
