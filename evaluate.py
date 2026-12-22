"""Evaluate codecs on a test set and write per-image CSVs. OWNER: Moatsm.

    python evaluate.py --dataset kodak --models jpeg
    python evaluate.py --dataset kodak --models bmshj2018-q1 bmshj2018-q2 bmshj2018-q3 bmshj2018-q4
    python evaluate.py --dataset kodak --models runs/w64_l0.0035/B_weights.pth.tar

Writes results/<dataset>/<model_id>.csv with common.CSV_COLUMNS, one row per image.
Images: DATA_DIR/kodak/: kodim01.png ... kodim24.png, 768 x 512 (or 512 x 768) RGB.
        DATA_DIR/tecnick/: 100 RGB images at 1200 x 1200, padded to 1216 x 1216.

JPEG (M1): Pillow, quality 5-95 step 5, subsampling=2 (4:2:0), optimize=False;
           bytes = the whole file including headers.
Learned:   CPU only. Pad to a multiple of 64 with zeros, split evenly on both sides.
           Bytes = a small header (H, W, string lengths) + the y and z strings.
           Decode, remove padding, clamp, round to uint8. Decoding is ScaleHyperprior.decompress()
           with a faster build of the entropy-model indexes (see _build_indexes()); the
           decoded images are bit-exact with CompressAI's.
Metrics (M1): bpp = 8 * bytes / (H * W) of the original image.
              PSNR on 8-bit RGB. MS-SSIM on RGB (pytorch_msssim, data_range=255),
              reported as -10 * log10(1 - MS-SSIM).
"""
# Type hints are stored as text and not evaluated at runtime, so hints such as `int | None`
# work on any Python 3 version.
from __future__ import annotations

import argparse
import csv
import io
import math
import os
import struct
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from compressai.entropy_models import GaussianConditional
from compressai.models import ScaleHyperprior
from PIL import Image
from pytorch_msssim import ms_ssim

import common
from common import CSV_COLUMNS, JPEG_QUALITIES, ResultRow, load_model

Uint8Image = npt.NDArray[np.uint8]  # (H, W, 3) RGB

PAD_MULTIPLE = 64  # total downsampling of ScaleHyperprior (g_a: 16, h_a: 4)
# Bitstream header: H, W (uint16 each), then the y and z string lengths (uint32 each), big-endian.
HEADER = struct.Struct(">HHII")


def _load_images(dataset: str) -> list[tuple[str, Uint8Image]]:
    """Return (file stem, RGB pixels) for every PNG in DATA_DIR/<dataset>, sorted by name."""
    folder = Path(common.DATA_DIR) / dataset
    if not folder.is_dir():
        raise FileNotFoundError(f"dataset folder {folder} does not exist")
    files = sorted(folder.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no PNG images in {folder}")
    images = []
    for f in files:
        with Image.open(f) as im:
            images.append((f.stem, np.array(im.convert("RGB"), dtype=np.uint8)))  # writable copy
    return images


def _metrics(orig: Uint8Image, rec: Uint8Image) -> tuple[float, float]:
    """PSNR (dB) and MS-SSIM dB of rec against orig, both 8-bit RGB of the same shape.

    Identical images give inf for both.
    """
    if orig.shape != rec.shape:
        raise ValueError(f"shape mismatch: {orig.shape} vs {rec.shape}")
    mse = float(np.mean((orig.astype(np.float64) - rec.astype(np.float64)) ** 2))
    psnr = math.inf if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
    # float32: half the time of float64; on Kodak JPEGs the MS-SSIM dB differs by < 0.002 dB.
    a = torch.from_numpy(orig).permute(2, 0, 1).unsqueeze(0).float()
    b = torch.from_numpy(rec).permute(2, 0, 1).unsqueeze(0).float()
    msssim = float(ms_ssim(a, b, data_range=255, size_average=True))
    msssim_db = math.inf if msssim >= 1 else -10 * math.log10(1 - msssim)
    return psnr, msssim_db


def _jpeg_roundtrip(img: Uint8Image, quality: int) -> tuple[bytes, Uint8Image]:
    """Encode img as a JPEG file (4:2:0) in memory and decode it again."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality, subsampling=2,
                              optimize=False)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as im:
        return data, np.array(im.convert("RGB"), dtype=np.uint8)


def _padding(h: int, w: int) -> tuple[int, int, int, int]:
    """(left, right, top, bottom) zero padding that makes h and w multiples of PAD_MULTIPLE."""
    ph = -h % PAD_MULTIPLE
    pw = -w % PAD_MULTIPLE
    return pw // 2, pw - pw // 2, ph // 2, ph - ph // 2


@torch.inference_mode()
def _encode_learned(model: ScaleHyperprior, img: Uint8Image) -> bytes:
    """Compress img into a self-contained bitstream: header + y string + z string."""
    h, w = img.shape[:2]
    if not (0 < h <= 0xFFFF and 0 < w <= 0xFFFF):
        raise ValueError(f"image size {w}x{h} does not fit the header")
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div(255)
    x = F.pad(x, _padding(h, w), mode="constant", value=0)
    out = model.compress(x)
    y_str, z_str = out["strings"][0][0], out["strings"][1][0]
    return HEADER.pack(h, w, len(y_str), len(z_str)) + y_str + z_str


def _build_indexes(gc: GaussianConditional, scales: torch.Tensor) -> torch.Tensor:
    """Same result as gc.build_indexes(scales), in one pass instead of len(scale_table) - 1.

    CompressAI starts every index at len(scale_table) - 1 and subtracts 1 for each table
    entry s (except the last) with scale <= s; that leaves the number of entries s < scale,
    which is what bucketize (right=False) returns for the sorted table.
    """
    scales = gc.lower_bound_scale(scales)
    return torch.bucketize(scales, gc.scale_table[:-1]).int()


def _decompress(model: ScaleHyperprior, strings: list[list[bytes]],
                shape: tuple[int, int]) -> torch.Tensor:
    """ScaleHyperprior.decompress() with _build_indexes(): the same x_hat, (1, 3, H, W)."""
    gc = model.gaussian_conditional
    z_hat = model.entropy_bottleneck.decompress(strings[1], shape)
    indexes = _build_indexes(gc, model.h_s(z_hat))
    y_hat = gc.decompress(strings[0], indexes, z_hat.dtype)
    return model.g_s(y_hat).clamp_(0, 1)


def _decompress_compressai(model: ScaleHyperprior, strings: list[list[bytes]],
                           shape: tuple[int, int]) -> torch.Tensor:
    """CompressAI's own ScaleHyperprior.decompress(), with GaussianConditional.build_indexes():
    the same x_hat as _decompress(). report_results.index_saving() times the two."""
    return model.decompress(strings, shape)["x_hat"]


@torch.inference_mode()
def _decode_learned(model: ScaleHyperprior, data: bytes,
                    decompress: Callable[[ScaleHyperprior, list[list[bytes]], tuple[int, int]],
                                         torch.Tensor] = _decompress) -> Uint8Image:
    """Inverse of _encode_learned: bitstream -> (H, W, 3) uint8 RGB.

    decompress turns the strings into x_hat: _decompress() by default, or
    _decompress_compressai() to time CompressAI's own decoding.
    """
    h, w, ny, nz = HEADER.unpack_from(data)
    if len(data) != HEADER.size + ny + nz:
        raise ValueError(f"bitstream is {len(data)} bytes, header says {HEADER.size + ny + nz}")
    y_str = data[HEADER.size:HEADER.size + ny]
    z_str = data[HEADER.size + ny:]
    left, right, top, bottom = _padding(h, w)
    # z has the padded size divided by the total downsampling.
    z_shape = ((h + top + bottom) // PAD_MULTIPLE, (w + left + right) // PAD_MULTIPLE)
    x_hat = decompress(model, [[y_str], [z_str]], z_shape)
    x_hat = x_hat[0, :, top:top + h, left:left + w].clamp(0, 1)
    return x_hat.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()


def _row(image: str, img: Uint8Image, data: bytes, rec: Uint8Image, **model_fields) -> ResultRow:
    """Build one ResultRow from the original, the bitstream and the reconstruction."""
    h, w = img.shape[:2]
    psnr, msssim_db = _metrics(img, rec)
    row = {"image": image, **model_fields, "num_bytes": len(data),
           "bpp": 8 * len(data) / (h * w), "psnr": psnr, "msssim_db": msssim_db}
    return {k: row[k] for k in CSV_COLUMNS}  # type: ignore[return-value]


def _write_csv(path: Path, rows: Sequence[ResultRow]) -> None:
    """Write rows to path with CSV_COLUMNS, replacing it atomically. None -> empty cell."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: "" if v is None else v for k, v in r.items()})
    os.replace(tmp, path)


def _evaluate_jpeg(images: list[tuple[str, Uint8Image]], out_dir: Path) -> list[ResultRow]:
    all_rows: list[ResultRow] = []
    for q in JPEG_QUALITIES:
        model_id = f"jpeg_q{q}"
        rows = []
        for name, img in images:
            data, rec = _jpeg_roundtrip(img, q)
            rows.append(_row(name, img, data, rec, model_id=model_id, family="jpeg",
                             variant=None, width=None, lmbda=None, quality=q, reading=None))
        _write_csv(out_dir / f"{model_id}.csv", rows)
        print(f"{model_id}: bpp {np.mean([r['bpp'] for r in rows]):.4f} "
              f"PSNR {np.mean([r['psnr'] for r in rows]):.2f} dB")
        all_rows.extend(rows)
    return all_rows


def _evaluate_learned(spec: str, images: list[tuple[str, Uint8Image]], out_dir: Path,
                      seen: set[str]) -> list[ResultRow]:
    if not spec.startswith("bmshj2018-q") and not Path(spec).is_file():
        raise FileNotFoundError(f"checkpoint {spec} does not exist")
    model, info = load_model(spec, device="cpu")
    model_id = info["model_id"]
    if model_id in seen:
        raise ValueError(f"{spec} gives model_id {model_id}, which was already evaluated")
    seen.add(model_id)
    quality = int(spec.removeprefix("bmshj2018-q")) if info["family"] == "pretrained" else None
    rows = []
    for name, img in images:
        data = _encode_learned(model, img)
        rec = _decode_learned(model, data)  # decode from the bytes alone, as a receiver would
        rows.append(_row(name, img, data, rec, model_id=model_id, family=info["family"],
                         variant=info["variant"], width=info["width"], lmbda=info["lmbda"], quality=quality,
                         reading=info["reading"]))
    _write_csv(out_dir / f"{model_id}.csv", rows)
    print(f"{model_id}: bpp {np.mean([r['bpp'] for r in rows]):.4f} "
          f"PSNR {np.mean([r['psnr'] for r in rows]):.2f} dB")
    return rows


def evaluate(models: Sequence[str | Path], dataset: str = "kodak") -> list[ResultRow]:
    """Compress and decompress every image of a test set with each model, and record the results.

        rows = evaluate(["jpeg", "bmshj2018-q1", "runs/w64_l0.0035/B_weights.pth.tar"])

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
        ValueError: Two entries give the same model_id (e.g. B.pth.tar and B_weights.pth.tar).
    """
    if not models:
        raise ValueError("no models given")
    images = _load_images(dataset)
    out_dir = Path(common.RESULTS_DIR) / dataset
    rows: list[ResultRow] = []
    seen: set[str] = set()
    for spec in map(str, models):
        if spec == "jpeg":
            if "jpeg" in seen:
                raise ValueError("'jpeg' given twice")
            seen.add("jpeg")
            rows.extend(_evaluate_jpeg(images, out_dir))
        else:
            rows.extend(_evaluate_learned(spec, images, out_dir, seen))
    return rows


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
