"""Prepare DIV2K once. OWNER: Ahmed.

    python prepare_data.py --train-src DIV2K_train_HR --valid-src DIV2K_valid_HR

Writes to DATA_DIR:
  div2k_train.u8 + div2k_train.json   the 800 training images decoded into one flat uint8
                                      memmap (HxWx3 RGB each, concatenated); the JSON lists
                                      name, offset, height, width per image
  div2k_val512/0801.png ... 0900.png  512x512 centre crops, top = (H-512)//2, left = (W-512)//2
"""
import argparse

from common import DATA_DIR


def prepare_train(src, out_dir=DATA_DIR):
    """Decode the 800 DIV2K training PNGs in `src` into out_dir/div2k_train.u8 + .json."""
    raise NotImplementedError("Ahmed")


def prepare_val(src, out_dir=DATA_DIR, size=512):
    """Write centre crops of the 100 DIV2K validation PNGs in `src` to out_dir/div2k_val512/."""
    raise NotImplementedError("Ahmed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-src", required=True)
    p.add_argument("--valid-src", required=True)
    p.add_argument("--out-dir", default=DATA_DIR)
    args = p.parse_args()
    prepare_train(args.train_src, args.out_dir)
    prepare_val(args.valid_src, args.out_dir)


if __name__ == "__main__":
    main()
