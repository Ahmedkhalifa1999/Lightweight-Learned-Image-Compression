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
import json
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import numpy.typing as npt
from PIL import Image

from common import DATA_DIR


class TrainEntry(TypedDict):
    """One image's record in div2k_train.json."""

    name: str    # source file name, e.g. "0001.png"
    offset: int  # index of the image's first byte in div2k_train.u8
    height: int  # pixels
    width: int   # pixels


def _list_pngs(src: str | Path, expected: int) -> list[Path]:
    """Return the PNGs directly inside src, sorted by file name, checking there are `expected`.

    Raises:
        FileNotFoundError: src is not a folder, or it holds a different number of PNGs.
    """
    src = Path(src)
    if not src.is_dir():
        raise FileNotFoundError(f"{src} is not a folder")
    files = sorted(src.glob("*.png"))  # names are zero-padded, so this is numeric order
    if len(files) != expected:
        raise FileNotFoundError(f"expected {expected} PNGs in {src}, found {len(files)}")
    return files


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
        ValueError: An image decodes to a different size than its PNG header reports.
    """
    files = _list_pngs(src, 800)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: read only the PNG headers (Image.open does not decode pixels) to get each size,
    # so the memmap can be allocated once with its exact total length.
    index: list[TrainEntry] = []
    offset = 0
    for f in files:
        with Image.open(f) as im:
            width, height = im.size  # PIL reports (width, height)
        index.append({"name": f.name, "offset": offset, "height": height, "width": width})
        offset += height * width * 3

    # Remove an earlier run's JSON before touching the array, so a crash during this run
    # cannot leave a half-written array next to a JSON that says it is complete.
    json_path = out_dir / "div2k_train.json"
    json_path.unlink(missing_ok=True)

    # Pass 2: decode each image and copy its pixels into its own slice of the memmap.
    arr_path = out_dir / "div2k_train.u8"
    arr: np.memmap[Any, np.dtype[np.uint8]] = np.memmap(
        arr_path, dtype=np.uint8, mode="w+", shape=(offset,))
    for f, entry in zip(files, index):
        with Image.open(f) as im:
            # (H, W, 3) uint8; convert() guards against RGBA/L
            pixels: npt.NDArray[np.uint8] = np.asarray(im.convert("RGB"))
        if pixels.shape != (entry["height"], entry["width"], 3):
            raise ValueError(f"{f}: decoded shape {pixels.shape} does not match its header")
        start = entry["offset"]
        arr[start:start + pixels.size] = pixels.reshape(-1)  # row-major: row, column, channel
    arr.flush()  # write everything to disk
    del arr      # close the memmap

    # Written last, so a JSON next to the array means the array is complete.
    with open(json_path, "w") as fp:
        json.dump(index, fp, indent=1)
    return arr_path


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
        ValueError: An image is smaller than size x size.
    """
    files = _list_pngs(src, 100)
    crop_dir = Path(out_dir) / f"div2k_val{size}"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        with Image.open(f) as im:
            rgb: Image.Image = im.convert("RGB")
        width, height = rgb.size
        if height < size or width < size:
            raise ValueError(f"{f} is {width}x{height}, smaller than the {size}x{size} crop")
        top, left = (height - size) // 2, (width - size) // 2
        # PIL's crop box is (left, upper, right, lower); right and lower are exclusive.
        rgb.crop((left, top, left + size, top + size)).save(crop_dir / f.name)  # PNG is lossless
    return crop_dir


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
