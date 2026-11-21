"""BD-rate tables from the per-image CSVs. OWNER: Moatsm.

    python bdrate.py --dataset kodak

Average bpp and each metric over images per model_id, then group into curves (4 points each):
"jpeg", "bmshj2018", and ours as "w64_B", "w64_T", ...

BD-rate (VCEG-M33): cubic fit of log(rate) vs distortion, over the overlapping range.
Tables, for PSNR and MS-SSIM dB: every curve vs jpeg; w32_X and w64_X vs w128_X (same reading).
"""
import argparse


def bd_rate(rate_anchor, dist_anchor, rate_test, dist_test):
    """Percent bitrate change of test vs anchor at equal quality (negative = fewer bits)."""
    raise NotImplementedError("Moatsm")


def bd_tables(dataset="kodak"):
    """Read results/<dataset>/*.csv and return the BD-rate rows:
    dicts with anchor, test, metric ('psnr' | 'msssim_db'), bd_rate."""
    raise NotImplementedError("Moatsm")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    args = p.parse_args()
    for row in bd_tables(args.dataset):
        print(row)


if __name__ == "__main__":
    main()
