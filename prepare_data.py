"""Prepare DIV2K once. OWNER: Ahmed.

    python prepare_data.py --train-src DIV2K_train_HR --valid-src DIV2K_valid_HR

Writes to DATA_DIR:
  div2k_train.u8 + div2k_train.json   the 800 training images decoded into one flat uint8
                                      memmap (HxWx3 RGB each, concatenated); the JSON lists
                                      name, offset, height, width per image
  div2k_val512/0801.png ... 0900.png  512x512 centre crops, top = (H-512)//2, left = (W-512)//2
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
from pathlib import Path

from common import DATA_DIR


def prepare_train(src: str | Path, out_dir: str | Path = DATA_DIR) -> Path:
    """Decode the DIV2K training images into one memory-mapped array for fast cropping.

    Decoding PNGs during training is too slow to keep the GPU busy, so train.py reads
    crops from this array instead.

    Args:
        src: Folder with DIV2K_train_HR: 0001.png ... 0800.png.
        out_dir: Folder to write into, created if needed.

    Returns:
        Path of the memmap, out_dir/div2k_train.u8. Next to it, div2k_train.json lists
        one {"name", "offset", "height", "width"} per image, in file-name order; image i
        is array[offset : offset + height * width * 3] reshaped to (height, width, 3), RGB.

    Raises:
        FileNotFoundError: src is missing or does not contain 800 PNGs.
    """
    raise NotImplementedError("Ahmed")


def prepare_val(src: str | Path, out_dir: str | Path = DATA_DIR, size: int = 512) -> Path:
    """Write the fixed centre crops of the DIV2K validation images.

    Args:
        src: Folder with DIV2K_valid_HR: 0801.png ... 0900.png.
        out_dir: Folder to write into; crops go to out_dir/div2k_val512/.
        size: Crop side in pixels. The crop is top = (H - size) // 2, left = (W - size) // 2.

    Returns:
        The folder holding the 100 crops, named like the source files (0801.png ...).

    Raises:
        FileNotFoundError: src is missing or does not contain 100 PNGs.
    """
    raise NotImplementedError("Ahmed")


def main() -> None:
    """Command line: run prepare_train() and prepare_val()."""
    p = argparse.ArgumentParser()
    p.add_argument("--train-src", required=True)
    p.add_argument("--valid-src", required=True)
    p.add_argument("--out-dir", default=DATA_DIR)
    args = p.parse_args()
    prepare_train(args.train_src, args.out_dir)
    prepare_val(args.valid_src, args.out_dir)


if __name__ == "__main__":
    main()
