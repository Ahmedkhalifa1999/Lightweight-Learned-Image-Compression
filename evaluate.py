"""Evaluate codecs on a test set and write per-image CSVs. OWNER: Moatsm.

    python evaluate.py --dataset kodak --models jpeg
    python evaluate.py --dataset kodak --models bmshj2018-q1 bmshj2018-q2 bmshj2018-q3 bmshj2018-q4
    python evaluate.py --dataset kodak --models runs/w64_l0.0035/B.pth.tar

Writes results/<dataset>/<model_id>.csv with common.CSV_COLUMNS, one row per image.
Images: DATA_DIR/kodak/kodim01.png ... kodim24.png.

JPEG (M1): Pillow, quality 5-95 step 5, subsampling=2 (4:2:0), optimize=False;
           bytes = the whole file including headers.
Learned:   CPU only. Pad to a multiple of 64 with zeros, split evenly on both sides.
           Bytes = a small header (H, W, string lengths) + the y and z strings.
           Decode, remove padding, clamp, round to uint8.
Metrics (M1): bpp = 8 * bytes / (H * W) of the original image.
              PSNR on 8-bit RGB. MS-SSIM on RGB (pytorch_msssim, data_range=255),
              reported as -10 * log10(1 - MS-SSIM).
"""
import argparse


def evaluate(models, dataset="kodak"):
    """Evaluate each model spec ('jpeg' = the whole quality sweep, 'bmshj2018-qN', or a
    checkpoint path). Writes one CSV per model_id and returns all rows as dicts."""
    raise NotImplementedError("Moatsm")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    p.add_argument("--models", nargs="+", required=True,
                   help="'jpeg', 'bmshj2018-qN', or checkpoint paths")
    args = p.parse_args()
    evaluate(args.models, args.dataset)


if __name__ == "__main__":
    main()
