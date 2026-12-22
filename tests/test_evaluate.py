"""Validation of evaluate.py on small synthetic images (no Kodak or downloads needed), and of
the model variants: building, checkpoints, complexity and training steps on the CPU.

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
from compressai.layers import GDN
from compressai.losses import RateDistortionLoss
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import bdrate  # noqa: E402
import evaluate as ev  # noqa: E402
import report_results as rr  # noqa: E402
import train  # noqa: E402

NEW_VARIANTS = ("w64m48", "w64m192", "t64", "w96")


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

    def _checkpoint(self, variant: str = "w32", lmbda: float = 0.0035,
                    reading: common.Reading = "B", legacy: bool = False) -> Path:
        """An untrained model's weights file, saved the way train.py saves one. legacy=True
        leaves out "variant", like the files written before the variants existed."""
        torch.manual_seed(0)
        model = common.build_model(variant)
        weights = dict(train._weights(model, variant, lmbda, 10, reading, "cpu", 1.0))
        if legacy:
            del weights["variant"]
        path = self.root / f"{variant}_{reading}_weights.pth.tar"
        torch.save(weights, path)
        return path

    def test_jpeg_sweep(self) -> None:
        rows = ev.evaluate(["jpeg"], "toy")
        qualities = list(common.JPEG_QUALITIES)
        self.assertEqual(len(rows), len(qualities) * len(self.images))
        for q in qualities:
            csv_rows = self._read_csv(f"jpeg_q{q}")
            self.assertEqual([r["image"] for r in csv_rows], sorted(self.images))
            for r in csv_rows:
                self.assertEqual((r["family"], r["variant"], r["quality"], r["width"], r["lmbda"],
                                  r["reading"]), ("jpeg", "", str(q), "", "", ""))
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
        self.assertEqual({r["variant"] for r in csv_rows}, {"w32"})
        for r in rows:
            self.assertEqual((r["model_id"], r["family"], r["variant"], r["width"], r["lmbda"],
                              r["quality"], r["reading"]),
                             ("w32_l0.0035_B", "ours", "w32", 32, 0.0035, None, "B"))
            h, w = self.images[r["image"]].shape[:2]
            self.assertAlmostEqual(r["bpp"], 8 * r["num_bytes"] / (h * w))
            self.assertGreater(r["num_bytes"], ev.HEADER.size)
            self.assertTrue(math.isfinite(r["psnr"]))

    def test_learned_bitstream_roundtrip(self) -> None:
        img = self.images["img_b"]  # 257 x 193
        for variant in ("w32", "t64"):  # t64: the tapered decoder, reloaded from its checkpoint
            with self.subTest(variant=variant):
                model, _ = common.load_model(self._checkpoint(variant))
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

    def test_decoding_is_bit_exact(self) -> None:
        # _decode_learned (bucketize indexes) gives the same pixels as ScaleHyperprior.decompress().
        img = self.images["img_a"]
        for variant in ("w32", "t64"):
            with self.subTest(variant=variant):
                model, _ = common.load_model(self._checkpoint(variant))
                data = ev._encode_learned(model, img)
                h, w, ny, nz = ev.HEADER.unpack_from(data)
                y_str, z_str = data[ev.HEADER.size:ev.HEADER.size + ny], data[ev.HEADER.size + ny:]
                left, right, top, bottom = ev._padding(h, w)
                z_shape = ((h + top + bottom) // ev.PAD_MULTIPLE, (w + left + right) // ev.PAD_MULTIPLE)
                with torch.inference_mode():
                    x_hat = model.decompress([[y_str], [z_str]], z_shape)["x_hat"]
                ref = x_hat[0, :, top:top + h, left:left + w].clamp(0, 1).mul(255).round()
                ref = ref.to(torch.uint8).permute(1, 2, 0).numpy()
                np.testing.assert_array_equal(ev._decode_learned(model, data), ref)
                # The CompressAI version that report_results.index_saving() times.
                np.testing.assert_array_equal(
                    ev._decode_learned(model, data, decompress=ev._decompress_compressai), ref)

    def test_bucketize_indexes(self) -> None:
        model = common.build_model("w64")
        model.update(force=True)  # fills the scale table
        gc = model.gaussian_conditional
        table = gc.scale_table
        g = torch.Generator().manual_seed(0)
        random = torch.exp(torch.empty(2, 96, 12, 17).uniform_(-6, 7, generator=g))
        special = torch.cat([
            torch.tensor([-1.0, 0.0, 1e-6, float(table[0]) / 2]),  # below the lower bound
            table, torch.nextafter(table, torch.full_like(table, math.inf)),  # at and just above entries
            torch.nextafter(table, torch.zeros_like(table)),                   # just below entries
            table[-1] * torch.tensor([1.5, 10.0, 1e6]),         # above the largest entry
        ])
        for scales in (random, special):
            expected = gc.build_indexes(scales)
            got = ev._build_indexes(gc, scales)
            self.assertEqual(got.dtype, expected.dtype)
            self.assertTrue(torch.equal(got, expected))
        self.assertEqual(int(ev._build_indexes(gc, special).min()), 0)
        self.assertEqual(int(ev._build_indexes(gc, special).max()), len(table) - 1)

    def test_tapered_checkpoint_reloads(self) -> None:
        path = self._checkpoint("t64")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual((saved["variant"], saved["N"], saved["M"], saved["width"]),
                         ("t64", 64, 96, 64))
        model, info = common.load_model(path)
        self.assertEqual(info, {"model_id": "t64_l0.0035_B", "family": "ours", "variant": "t64",
                                "width": 64, "lmbda": 0.0035, "reading": "B"})
        self.assertEqual([l.out_channels for l in model.g_s
                          if isinstance(l, torch.nn.ConvTranspose2d)], [128, 80, 32, 3])
        # The tapered decoder's weights are the saved ones.
        loaded = model.state_dict()
        for k, v in saved["state_dict"].items():
            if k.startswith("g_s."):
                self.assertTrue(torch.equal(loaded[k], v), k)

    def test_checkpoint_without_variant(self) -> None:
        path = self._checkpoint("w64", legacy=True)
        self.assertNotIn("variant", torch.load(path, map_location="cpu", weights_only=True))
        model, info = common.load_model(path)
        self.assertEqual((info["variant"], info["model_id"], info["width"]),
                         ("w64", "w64_l0.0035_B", 64))
        self.assertEqual((model.N, model.M), (64, 96))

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


class BDRateTest(unittest.TestCase):
    # Bit-rate factor of each variant's synthetic curve against w128's (same quality).
    SCALE = {"w128": 1.0, "w96": 1.05, "w64": 1.1, "t64": 1.12, "w64m192": 1.15,
             "w64m48": 1.2, "w32": 1.3}

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results = Path(tmp.name)
        patch = mock.patch.object(common, "RESULTS_DIR", self.results)
        patch.start()
        self.addCleanup(patch.stop)

    def _write(self, model_id: str, legacy: bool = False, **fields) -> None:
        """One CSV with one image. legacy=True leaves out the variant column, as in CSVs
        written before the variants existed."""
        columns = [c for c in common.CSV_COLUMNS if not (legacy and c == "variant")]
        row = {"image": "img", "model_id": model_id, "num_bytes": 1, **fields}
        path = self.results / "toy" / f"{model_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in columns})

    def _curve(self, scale: float, **fields) -> None:
        for i, lmbda in enumerate(common.LAMBDAS):
            self._write(f"{fields.get('variant') or 'x'}_{lmbda}_{fields.get('reading', '')}"
                        f"{fields.get('quality', '')}", lmbda=lmbda,
                        bpp=scale * 0.1 * 2 ** i, psnr=28 + 2 * i, msssim_db=10 + i, **fields)

    def test_curve_names(self) -> None:
        ours = {"family": "ours", "model_id": "m", "reading": "T"}
        for variant, (n, _, _) in common.VARIANTS.items():
            self.assertEqual(bdrate._curve_name({**ours, "variant": variant, "width": str(n)}),
                             f"{variant}_T")
        # w64m48, w64m192 and t64 all have width 64 but keep their own curves.
        self.assertEqual(len({bdrate._curve_name({**ours, "variant": v, "width": "64"})
                              for v in ("w64", "w64m48", "w64m192", "t64")}), 4)
        # A row without a variant (old CSVs) is named after its width.
        self.assertEqual(bdrate._curve_name({**ours, "width": "64"}), "w64_T")
        self.assertEqual(bdrate._curve_name({**ours, "width": "128", "reading": "B"}), "w128_B")
        self.assertEqual(bdrate._curve_name({"family": "jpeg", "model_id": "jpeg_q5"}), "jpeg")
        self.assertEqual(bdrate._curve_name({"family": "pretrained", "model_id": "q1"}), "bmshj2018")

    def test_bd_anchors(self) -> None:
        for variant, scale in self.SCALE.items():
            for reading in ("B", "T"):
                width = common.VARIANTS[variant].N
                if variant == "w128" and reading == "B":  # an old CSV, without variant
                    self._curve(scale, legacy=True, family="ours", width=width, reading=reading)
                else:
                    self._curve(scale, family="ours", variant=variant, width=width, reading=reading)
        self._curve(2.0, family="jpeg", quality=0)
        curves = bdrate.load_curves("toy")
        self.assertEqual(set(curves), {"jpeg"} | {f"{v}_{r}" for v in self.SCALE for r in "BT"})
        rows = bdrate.bd_tables("toy")
        pairs = {(r["anchor"], r["test"]) for r in rows if r["metric"] == "psnr"}
        expected = {("jpeg", c) for c in curves if c != "jpeg"}
        for r in "BT":
            expected |= {(f"w128_{r}", f"{v}_{r}") for v in ("w32", "w64", "w96")}
            expected |= {(f"w64_{r}", f"{v}_{r}") for v in ("w64m48", "w64m192", "t64")}
            expected |= {(f"w32_{r}", f"w64m48_{r}"), (f"w128_{r}", f"w64m192_{r}")}  # same M
        self.assertEqual(pairs, expected)
        self.assertEqual(len(rows), 2 * len(expected))  # PSNR and MS-SSIM dB
        values = {(r["anchor"], r["test"], r["metric"]): r["bd_rate"] for r in rows}
        for v, anchor in [*bdrate.ANCHORS.items(), *((t, a) for a, t in bdrate.SAME_M_PAIRS)]:
            want = 100 * (self.SCALE[v] / self.SCALE[anchor] - 1)
            self.assertAlmostEqual(values[f"{anchor}_T", f"{v}_T", "psnr"], want, places=6)
        self.assertAlmostEqual(values["w128_B", "w32_B", "msssim_db"], 30.0, places=6)

    def test_bd_rate_fixed_range(self) -> None:
        r, d = [0.1, 0.2, 0.4, 0.8], [28.0, 30.0, 32.0, 34.0]
        self.assertAlmostEqual(bdrate.bd_rate(r, d, [0.9 * x for x in r], d, rng=(29, 31)), -10.0)
        with self.assertRaises(ValueError):
            bdrate.bd_rate(r, d, r, [x + 3 for x in d], rng=(28, 34))  # beyond the shared range


class VariantTest(unittest.TestCase):
    def test_every_variant_builds(self) -> None:
        for variant, (n, m, decoder) in common.VARIANTS.items():
            with self.subTest(variant=variant):
                model = common.build_model(variant)
                self.assertEqual((model.N, model.M), (n, m))
                self.assertEqual(model.g_a[0].out_channels, n)   # analysis filters
                self.assertEqual(model.g_a[-1].out_channels, m)  # latent channels
                self.assertEqual(model.g_s[0].in_channels, m)
                self.assertEqual(model.g_s[-1].out_channels, 3)
                self.assertEqual(model.entropy_bottleneck.channels, n)
                if decoder == "uniform":
                    self.assertEqual([l.out_channels for l in model.g_s[:-1:2]], [n, n, n])
        # The widths of the first 12 runs keep their N and M: checkpoints written before the
        # variants existed are loaded as w<width>.
        self.assertEqual({v: tuple(common.VARIANTS[v][:2]) for v in ("w32", "w64", "w128")},
                         {"w32": (32, 48), "w64": (64, 96), "w128": (128, 192)})
        with self.assertRaises(ValueError):
            common.build_model("w48")

    def test_run_name(self) -> None:
        self.assertEqual(common.run_name("w64", 0.0035), "w64_l0.0035")  # unchanged
        self.assertEqual(common.run_name("w64m192", 0.013), "w64m192_l0.0130")
        self.assertEqual(common.run_name("t64", 0.0018), "t64_l0.0018")

    def test_tapered_decoder(self) -> None:
        t64, w64 = common.build_model("t64"), common.build_model("w64")
        deconvs = [l for l in t64.g_s if isinstance(l, torch.nn.ConvTranspose2d)]
        self.assertEqual([(l.in_channels, l.out_channels) for l in deconvs],
                         [(96, 128), (128, 80), (80, 32), (32, 3)])
        gdns = [l for l in t64.g_s if isinstance(l, GDN)]
        self.assertEqual([g.beta.numel() for g in gdns], [128, 80, 32])
        self.assertTrue(all(g.inverse for g in gdns))
        # Same layer order as the default g_s: the state_dict keys are W64's, and everything
        # outside g_s has W64's shapes.
        self.assertEqual(list(t64.state_dict()), list(w64.state_dict()))
        for k, v in w64.state_dict().items():
            if not k.startswith("g_s."):
                self.assertEqual(t64.state_dict()[k].shape, v.shape, k)
        # Each layer doubles the resolution: 1/16 -> 1/8 -> 1/4 -> 1/2 -> full.
        with torch.no_grad():
            self.assertEqual(t64.g_s(torch.zeros(1, 96, 4, 6)).shape, (1, 3, 64, 96))

    def test_decoder_macs(self) -> None:
        h, w = rr.KODAK_HW
        y = torch.zeros(1, 96, h // 16, w // 16)
        # The decoder convolutions cost the same: 9.8 kMAC/pixel for both.
        for variant in ("w64", "t64"):
            g_s = common.build_model(variant).g_s
            self.assertEqual(rr._macs(g_s, y, gdn=False), 9800 * h * w, variant)
        # With IGDN counted, the whole decoder (g_s + h_s): 11.05 vs 11.48 kMAC/pixel.
        with tempfile.TemporaryDirectory() as tmp:
            rows = {r["variant"]: r for r in rr.complexity(Path(tmp))}
        self.assertEqual(list(rows), list(common.VARIANTS))
        self.assertEqual(rows["t64"]["kmac_per_px_decoder"], 11.05)
        self.assertEqual(rows["w64"]["kmac_per_px_decoder"], 11.48)
        self.assertEqual(rows["t64"]["kmac_per_px_encoder"], rows["w64"]["kmac_per_px_encoder"])

    def test_train_steps_on_cpu(self) -> None:
        x = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))
        criterion = RateDistortionLoss(lmbda=0.0035)
        for variant in NEW_VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(0)
                model, optimizer, aux_optimizer = train._build(variant, torch.device("cpu"))
                model.train()
                g_s_before = {k: v.clone() for k, v in model.g_s.state_dict().items()}
                for _ in range(3):
                    losses = train._train_step(model, criterion, optimizer, aux_optimizer, x)
                    self.assertEqual(losses.shape, (4,))  # loss, bpp, mse, aux_loss
                    self.assertTrue(torch.isfinite(losses).all(), losses)
                self.assertFalse(all(torch.equal(g_s_before[k], v)
                                     for k, v in model.g_s.state_dict().items()))

    def test_train_argument_checks(self) -> None:
        # Checked before the GPU, so they run on any machine.
        with self.assertRaises(ValueError):
            train.train("w48", 0.0035, B=103924, T_hours=4)
        for variant in NEW_VARIANTS:  # only w128 may leave out B
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                train.train(variant, 0.0035, B=None, T_hours=4)


if __name__ == "__main__":
    unittest.main()
