"""Validation of evaluate.py on small synthetic images (no Kodak or downloads needed).

    python -m unittest discover -s tests
"""
from __future__ import annotations

import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from compressai.models import ScaleHyperprior
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import evaluate as ev  # noqa: E402


def _smooth_image(h: int, w: int, seed: int) -> np.ndarray:
    """A textured but compressible RGB test image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([128 + 100 * np.sin(xx / (7 + c) + yy / (11 + 2 * c)) for c in range(3)], -1)
    return np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)


class EvaluateTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.results = self.root / "results"
        # Sizes that are not multiples of 64, both orientations; > 160 px for MS-SSIM.
        self.images = {"img_a": _smooth_image(200, 300, 0), "img_b": _smooth_image(257, 193, 1)}
        (self.data / "toy").mkdir(parents=True)
        for name, img in self.images.items():
            Image.fromarray(img).save(self.data / "toy" / f"{name}.png")
        for patch in (mock.patch.object(common, "DATA_DIR", self.data),
                      mock.patch.object(common, "RESULTS_DIR", self.results)):
            patch.start()
            self.addCleanup(patch.stop)

    def _read_csv(self, model_id: str) -> list[dict[str, str]]:
        with open(self.results / "toy" / f"{model_id}.csv", newline="") as fp:
            reader = csv.DictReader(fp)
            self.assertEqual(reader.fieldnames, common.CSV_COLUMNS)
            return list(reader)

    def _checkpoint(self, width: int = 32, lmbda: float = 0.0035, reading: str = "B") -> Path:
        torch.manual_seed(0)
        n, m = common.WIDTHS[width]
        model = ScaleHyperprior(n, m)
        path = self.root / f"{reading}_weights.pth.tar"
        torch.save({"state_dict": model.state_dict(), "N": n, "M": m, "width": width,
                    "lmbda": lmbda, "iteration": 10, "reading": reading,
                    "gpu_name": "cpu", "elapsed_s": 1.0}, path)
        return path

    def test_jpeg_sweep(self) -> None:
        rows = ev.evaluate(["jpeg"], "toy")
        qualities = list(common.JPEG_QUALITIES)
        self.assertEqual(len(rows), len(qualities) * len(self.images))
        for q in qualities:
            csv_rows = self._read_csv(f"jpeg_q{q}")
            self.assertEqual([r["image"] for r in csv_rows], sorted(self.images))
            for r in csv_rows:
                self.assertEqual((r["family"], r["quality"], r["width"], r["lmbda"], r["reading"]),
                                 ("jpeg", str(q), "", "", ""))
        # Bytes are the whole JPEG file, and bpp uses the original image size.
        img = self.images["img_a"]
        data, _ = ev._jpeg_roundtrip(img, 50)
        self.assertEqual(data[:2], b"\xff\xd8")  # SOI marker: headers are included
        row = next(r for r in rows if r["model_id"] == "jpeg_q50" and r["image"] == "img_a")
        self.assertEqual(row["num_bytes"], len(data))
        self.assertAlmostEqual(row["bpp"], 8 * len(data) / (200 * 300))
        # Higher quality costs more bits and gives better quality.
        mean = lambda q, k: np.mean([r[k] for r in rows if r["model_id"] == f"jpeg_q{q}"])
        self.assertGreater(mean(95, "bpp"), mean(5, "bpp"))
        self.assertGreater(mean(95, "psnr"), mean(5, "psnr"))
        self.assertGreater(mean(95, "msssim_db"), mean(5, "msssim_db"))

    def test_learned_checkpoint(self) -> None:
        rows = ev.evaluate([self._checkpoint()], "toy")
        self.assertEqual(len(rows), len(self.images))
        csv_rows = self._read_csv("w32_l0.0035_B")
        self.assertEqual(len(csv_rows), len(self.images))
        for r in rows:
            self.assertEqual((r["model_id"], r["family"], r["width"], r["lmbda"],
                              r["quality"], r["reading"]),
                             ("w32_l0.0035_B", "ours", 32, 0.0035, None, "B"))
            h, w = self.images[r["image"]].shape[:2]
            self.assertAlmostEqual(r["bpp"], 8 * r["num_bytes"] / (h * w))
            self.assertGreater(r["num_bytes"], ev.HEADER.size)
            self.assertTrue(math.isfinite(r["psnr"]))

    def test_learned_bitstream_roundtrip(self) -> None:
        model, _ = common.load_model(self._checkpoint())
        img = self.images["img_b"]
        data = ev._encode_learned(model, img)
        h, w, ny, nz = ev.HEADER.unpack_from(data)
        self.assertEqual((h, w), img.shape[:2])
        self.assertEqual(len(data), ev.HEADER.size + ny + nz)
        rec = ev._decode_learned(model, data)
        self.assertEqual(rec.shape, img.shape)
        self.assertEqual(rec.dtype, np.uint8)
        # Decoding from bytes matches the model's direct (non-entropy-coded) reconstruction.
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255
        left, right, top, bottom = ev._padding(*img.shape[:2])
        with torch.inference_mode():
            x_hat = model(torch.nn.functional.pad(x, (left, right, top, bottom)))["x_hat"]
        ref = (x_hat[0, :, top:top + h, left:left + w].clamp(0, 1) * 255).round()
        diff = np.abs(ref.permute(1, 2, 0).numpy() - rec.astype(np.float32))
        self.assertLessEqual(diff.mean(), 0.5)
        with self.assertRaises(ValueError):
            ev._decode_learned(model, data[:-1])

    def test_padding(self) -> None:
        self.assertEqual(ev._padding(512, 768), (0, 0, 0, 0))
        self.assertEqual(ev._padding(200, 300), (10, 10, 28, 28))
        self.assertEqual(ev._padding(257, 193), (31, 32, 31, 32))

    def test_metrics(self) -> None:
        img = self.images["img_a"]
        self.assertEqual(ev._metrics(img, img), (math.inf, math.inf))
        noisy = img.astype(np.int16)
        noisy[::2] += 4
        noisy[1::2] -= 4
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        mse = np.mean((img.astype(np.float64) - noisy) ** 2)
        psnr, msssim_db = ev._metrics(img, noisy)
        self.assertAlmostEqual(psnr, 10 * math.log10(255 ** 2 / mse))
        self.assertGreater(msssim_db, 0)

    def test_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ev.evaluate(["jpeg"], "missing")
        with self.assertRaises(FileNotFoundError):
            ev.evaluate([self.root / "nope.pth.tar"], "toy")
        ckpt = self._checkpoint()
        with self.assertRaises(ValueError):
            ev.evaluate([ckpt, ckpt], "toy")


if __name__ == "__main__":
    unittest.main()
