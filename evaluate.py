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
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from common import ResultRow


def evaluate(models: Sequence[str | Path], dataset: str = "kodak") -> list[ResultRow]:
    """Compress and decompress every image of a test set with each model, and record the results.

        rows = evaluate(["jpeg", "bmshj2018-q1", "runs/w64_l0.0035/B.pth.tar"])

    Each image goes through encode -> bytes -> decode, so bpp comes from the real bitstream.
    For each model_id, all its rows are written to results/<dataset>/<model_id>.csv,
    replacing an existing file.

    Args:
        models: Each entry is "jpeg" (the whole quality sweep, one model_id per quality,
            e.g. "jpeg_q50"), "bmshj2018-q1" to "bmshj2018-q4", or a checkpoint path.
            Learned models are loaded with common.load_model().
        dataset: Folder name under DATA_DIR holding the test images, e.g. "kodak".

    Returns:
        All rows written, one per (model_id, image); see common.ResultRow.

    Raises:
        FileNotFoundError: The dataset folder or a checkpoint is missing.
    """
    raise NotImplementedError("Moatsm")


def main() -> None:
    """Command line: run evaluate() on --models."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="kodak")
    p.add_argument("--models", nargs="+", required=True,  # nargs="+": one or more values
                   help="'jpeg', 'bmshj2018-qN', or checkpoint paths")
    args = p.parse_args()
    evaluate(args.models, args.dataset)


if __name__ == "__main__":
    main()
