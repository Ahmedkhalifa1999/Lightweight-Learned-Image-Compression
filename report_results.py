"""Report results that evaluate.py, bdrate.py and plots.py do not produce. OWNER: Ahmed.

    python report_results.py --results-dir ../results --data-dir .. --refs ../compressai/results/image/kodak

Reads <results-dir>/runs/<run>/ (log.csv and the *_weights.pth.tar files) and the per-image
CSVs in <results-dir>/kodak/ (from evaluate.py), and writes into <results-dir>/:

    training_summary.csv   per run: iterations and training hours at B and T, r_w, LR halvings,
                           convergence, validation numbers at T, GPU clock (one row per run)
    rd_points_kodak.csv    each model's Kodak averages (bpp, PSNR, MS-SSIM dB)
    bdrate_kodak.csv       bdrate.bd_tables() with the quality range of each BD-rate
    complexity.csv         per width: parameters, encoder/decoder kMAC/pixel (Kodak size)
    decode_time.csv        per model: CPU decode time per Kodak image, entropy-estimated vs
                           real bpp
    reference_check.csv    our JPEG and pretrained curves against CompressAI's published
                           results, and BD-rates against the Balle and ELIC papers
    figures/training_curves.pdf, figures/kodak_psnr_T_context.pdf, figures/qualitative_*.png

Sections can be run alone with --only (e.g. --only complexity decode).

Complexity: MACs of Conv2d at output resolution, ConvTranspose2d at input resolution (each
input pixel is multiplied into a k x k x C_out kernel), and GDN/IGDN as a 1 x 1 convolution
(C x C per pixel); activations, entropy coding and additions are not counted. kMAC/pixel =
MACs / (H x W) of the input image, for a 768 x 512 Kodak image.

Decode time: CPU at 1 and 4 threads (see decode_time() for why not torch's default), entropy
decoding included (the bytes -> image path of evaluate.py). As in ELIC, the first 6 Kodak images are warm-up and the remaining 18
are averaged. B and T models of a width have the same architecture, so only T is timed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from compressai.layers import GDN
from compressai.models import ScaleHyperprior
from PIL import Image

import common
from common import LAMBDAS, WIDTHS, run_name
from train import LR

SECTIONS = ("training", "rd", "complexity", "decode", "reference", "qualitative", "curves")
WARMUP_IMAGES = 6
KODAK_HW = (512, 768)
COLORS = {32: "tab:blue", 64: "tab:orange", 128: "tab:green"}


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def _meta(path: Path) -> dict:
    c = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v for k, v in c.items() if k != "state_dict"}


def _read_log(path: Path) -> list[dict]:
    with open(path, newline="") as fp:
        return [{k: (v if k == "gpu_name" else float(v)) for k, v in r.items()}
                for r in csv.DictReader(fp)]


# --- training summary --------------------------------------------------------------------
def training_summary(res: Path) -> list[dict]:
    """One row per run: B and T readings, throughput, LR schedule, convergence."""
    rows = []
    for width in WIDTHS:
        for lmbda in LAMBDAS:
            d = res / "runs" / run_name(width, lmbda)
            log = _read_log(d / "log.csv")
            b, t = _meta(d / "B_weights.pth.tar"), _meta(d / "T_weights.pth.tar")
            end = _meta(d / "end_weights.pth.tar") if (d / "end_weights.pth.tar").exists() else None
            upto_t = [r for r in log if r["iteration"] <= t["iteration"]]
            def halvings(it: int) -> int:
                """LR halvings made at validations up to iteration it (log rows hold the LR
                after that validation's scheduler step)."""
                done = [r["lr"] for r in log if r["iteration"] <= it]
                return round(math.log2(LR / done[-1])) if done else 0
            last = upto_t[-1]  # validation row at (or just before) T
            rows.append({
                "run": run_name(width, lmbda), "width": width, "lmbda": lmbda,
                "B_iterations": b["iteration"], "B_hours": round(b["elapsed_s"] / 3600, 3),
                "T_iterations": t["iteration"], "T_hours": round(t["elapsed_s"] / 3600, 3),
                "it_per_s": round(t["iteration"] / t["elapsed_s"], 2),  # r_w, training time only
                "lr_halvings_by_B": halvings(b["iteration"]),
                "lr_halvings_by_T": halvings(t["iteration"]),
                "lr_at_T": last["lr"],
                # iterations (training hours) of the validations that halved the LR, up to T
                "lr_halved_at": " ".join(f"{int(r['iteration'])}({r['elapsed_s'] / 3600:.2f}h)"
                                         for prev, r in zip(log, log[1:])
                                         if r["lr"] < prev["lr"] and r["iteration"] <= t["iteration"]),
                "converged_at": end["iteration"] if end else "",
                "val_iteration": int(last["iteration"]),
                "val_bpp": round(last["val_bpp"], 4), "val_psnr": round(last["val_psnr"], 2),
                "gpu_clock_mhz_mean": round(np.mean([r["gpu_clock_mhz"] for r in upto_t])),
                "gpu_util_pct_mean": round(np.mean([r["gpu_util_pct"] for r in upto_t])),
                "gpu_name": t["gpu_name"],
                "validation_overhead_pct": round(100 * (last["wall_s"] / last["elapsed_s"] - 1), 2),
            })
    # Throughput drift against the other runs of the same width (M1: flag > 10%).
    for width in WIDTHS:
        group = [r for r in rows if r["width"] == width]
        mean = np.mean([r["it_per_s"] for r in group])
        for r in group:
            r["it_per_s_drift_pct"] = round(100 * (r["it_per_s"] / mean - 1), 2)
    _write(res / "training_summary.csv", rows)
    total_h = sum(r["T_hours"] for r in rows)
    print(f"  B = mean of the W128 iterations at T = "
          f"{np.mean([r['T_iterations'] for r in rows if r['width'] == 128]):.0f}; "
          f"summed training time of the 12 runs: {total_h:.2f} GPU-h")
    for width in WIDTHS:
        g = [r for r in rows if r["width"] == width]
        print(f"  W{width}: r_w = {np.mean([r['it_per_s'] for r in g]):.2f} it/s, "
              f"time to B = {np.mean([r['B_hours'] for r in g]):.2f} h, "
              f"max drift {max(abs(r['it_per_s_drift_pct']) for r in g):.1f}%")
    return rows


# --- RD points and BD-rates --------------------------------------------------------------
def rd_tables(res: Path) -> None:
    import bdrate
    curves = bdrate.load_curves("kodak")
    _write(res / "rd_points_kodak.csv",
           [{"curve": name, **p} for name, pts in curves.items() for p in pts])
    _write(res / "bdrate_kodak.csv", bdrate.bd_tables("kodak"))


# --- complexity --------------------------------------------------------------------------
def _macs(module: torch.nn.Module, x: torch.Tensor) -> int:
    """MACs of one forward pass of module on x (see the module docstring for the rules)."""
    total = 0

    def conv(m, inp, out):
        nonlocal total
        if isinstance(m, torch.nn.ConvTranspose2d):  # at input resolution
            h, w = inp[0].shape[-2:]
            total += h * w * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, torch.nn.Conv2d):
            h, w = out.shape[-2:]
            total += h * w * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, GDN):
            c, h, w = inp[0].shape[-3:]
            total += h * w * c * c

    hooks = [m.register_forward_hook(conv) for m in module.modules()
             if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d, GDN))]
    with torch.no_grad():
        module(x)
    for h in hooks:
        h.remove()
    return total


def complexity(res: Path) -> list[dict]:
    h, w = KODAK_HW
    rows = []
    for width, (n, m) in WIDTHS.items():
        model = ScaleHyperprior(n, m).eval()
        x = torch.zeros(1, 3, h, w)
        y = model.g_a(x)
        z = model.h_a(torch.abs(y))
        count = lambda mod: sum(p.numel() for p in mod.parameters())
        macs = {"g_a": _macs(model.g_a, x), "h_a": _macs(model.h_a, torch.abs(y)),
                "h_s": _macs(model.h_s, z), "g_s": _macs(model.g_s, y)}
        rows.append({
            "width": width, "N": n, "M": m,
            "params_total": count(model),
            "params_encoder": count(model.g_a) + count(model.h_a),
            "params_decoder": count(model.g_s) + count(model.h_s),
            "params_entropy": count(model.entropy_bottleneck) + count(model.gaussian_conditional),
            "kmac_per_px_g_s": round(macs["g_s"] / (h * w) / 1e3, 2),
            "kmac_per_px_h_s": round(macs["h_s"] / (h * w) / 1e3, 2),
            "kmac_per_px_decoder": round((macs["g_s"] + macs["h_s"]) / (h * w) / 1e3, 2),
            "kmac_per_px_encoder": round((macs["g_a"] + macs["h_a"]) / (h * w) / 1e3, 2),
        })
    _write(res / "complexity.csv", rows)
    return rows


# --- decode time and entropy estimate ----------------------------------------------------
TIMING_THREADS = (1, 4)


def decode_time(res: Path, thread_counts: tuple[int, ...] = TIMING_THREADS) -> list[dict]:
    """Encode/decode time per Kodak image at fixed CPU thread counts (one row per model and count).

    The thread count is fixed, and kept within the laptop's 6 P-cores (Core Ultra 7 255H:
    6 P + 8 E + 2 LP-E cores, 16 vCPUs under WSL). torch's default, one thread per vCPU,
    oversubscribes the machine: whenever another process runs, one thread is descheduled and
    the rest spin at every barrier, which hits CompressAI's many small entropy-model operations
    (GaussianConditional.build_indexes: 63 passes over the scale tensor) hardest. W128 decode
    measured 1040 ms at 16 threads vs 180-198 ms at 6-14; beyond 6 threads the E-cores add
    little (198 -> 180 ms).
    """
    import evaluate as ev
    images = ev._load_images("kodak")
    specs = [str(res / "runs" / run_name(w, l) / "T_weights.pth.tar") for w in WIDTHS for l in LAMBDAS]
    specs += [f"bmshj2018-q{q}" for q in range(1, len(LAMBDAS) + 1)]
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
               platform.processor())
    rows = []
    for threads, spec in ((n, s) for n in thread_counts for s in specs):
        torch.set_num_threads(threads)
        model, info = common.load_model(spec)
        dec, enc, est, real = [], [], [], []
        for i, (_, img) in enumerate(images):
            t0 = time.perf_counter()
            data = ev._encode_learned(model, img)
            t1 = time.perf_counter()
            ev._decode_learned(model, data)
            t2 = time.perf_counter()
            h, w = img.shape[:2]
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div(255)
            x = torch.nn.functional.pad(x, ev._padding(h, w))
            with torch.inference_mode():
                lik = model(x)["likelihoods"]
            est.append(float(sum(-torch.log2(l).sum() for l in lik.values())) / (h * w))
            real.append(8 * len(data) / (h * w))
            if i >= WARMUP_IMAGES:
                enc.append(t1 - t0)
                dec.append(t2 - t1)
        rows.append({
            "model_id": info["model_id"], "width": info["width"] or 128, "lmbda": info["lmbda"],
            "decode_ms": round(1e3 * np.mean(dec), 1), "decode_ms_std": round(1e3 * np.std(dec), 1),
            "encode_ms": round(1e3 * np.mean(enc), 1),
            "bpp_real": round(np.mean(real), 4), "bpp_entropy_estimate": round(np.mean(est), 4),
            "real_vs_estimate_pct": round(100 * (np.mean(real) / np.mean(est) - 1), 2),
            "cpu": cpu, "threads": threads,
            "images_timed": len(dec),
        })
        print(f"  {threads:>2} thr {info['model_id']:<16} decode {rows[-1]['decode_ms']:7.1f} ms  "
              f"bpp real {rows[-1]['bpp_real']:.4f} est {rows[-1]['bpp_entropy_estimate']:.4f}")
    _write(res / "decode_time.csv", rows)
    return rows


# --- reference checks --------------------------------------------------------------------
MIN_OVERLAP_DB = 1.0  # a BD-rate over less shared quality range than this is not reported


def _msssim_db_of_mean(res: Path, model_id: str) -> float:
    """MS-SSIM averaged over images first, then converted to dB: CompressAI's convention.

    Ours (bdrate.load_curves) averages the per-image dB values instead, which is always at
    least as high (the dB conversion is convex), so only this value compares with CompressAI's.
    """
    with open(res / "kodak" / f"{model_id}.csv", newline="") as fp:
        s = [1 - 10 ** (-float(r["msssim_db"]) / 10) for r in csv.DictReader(fp)]
    return -10 * math.log10(1 - float(np.mean(s)))


def reference_check(res: Path, refs: Path) -> list[dict]:
    import bdrate
    curves = bdrate.load_curves("kodak")
    load = lambda f: json.loads((refs / f).read_text())["results"]
    rows = []
    # Point-by-point: our pretrained evaluation vs CompressAI's published inference results.
    pub = load("compressai-bmshj2018-hyperprior_mse_cpu.json")
    for q, p in enumerate(curves.get("bmshj2018", []), 1):
        rows.append({"check": f"bmshj2018-q{q} vs CompressAI published", "ours_bpp": round(p["bpp"], 4),
                     "ref_bpp": round(pub["bpp"][q - 1], 4), "ours_psnr": round(p["psnr"], 3),
                     "ref_psnr": round(pub["psnr-rgb"][q - 1], 3),
                     "ours_msssim_db": round(p["msssim_db"], 3),
                     "ours_msssim_db_of_mean": round(_msssim_db_of_mean(res, p["model_id"]), 3),
                     "ref_msssim_db": round(-10 * math.log10(1 - pub["ms-ssim-rgb"][q - 1]), 3),
                     "bd_rate_pct": "", "range_db": ""})
    jp = load("jpeg.json")
    for p in curves["jpeg"]:
        q = int(p["model_id"].removeprefix("jpeg_q"))
        if q % 10 == 0 or q == 5:
            k = q // 5 - 1  # jpeg.json lists qualities 5, 10, ..., 95
            rows.append({"check": f"jpeg_q{q} vs CompressAI jpeg.json", "ours_bpp": round(p["bpp"], 4),
                         "ref_bpp": round(jp["bpp"][k], 4), "ours_psnr": round(p["psnr"], 3),
                         "ref_psnr": round(jp["psnr-rgb"][k], 3), "ours_msssim_db": round(p["msssim_db"], 3),
                         "ours_msssim_db_of_mean": round(_msssim_db_of_mean(res, p["model_id"]), 3),
                         "ref_msssim_db": round(-10 * math.log10(1 - jp["ms-ssim-rgb"][k]), 3),
                         "bd_rate_pct": "", "range_db": ""})
    # BD-rates (PSNR) against published curves: the pipeline check and the ELIC context.
    pairs = [("CompressAI published bmshj2018", "compressai-bmshj2018-hyperprior_mse_cpu.json", "bmshj2018"),
             ("Balle et al. 2018 paper", "paper-bmshj2018-hyperprior.json", "bmshj2018"),
             ("Balle et al. 2018 paper", "paper-bmshj2018-hyperprior.json", "w128_T"),
             ("ELIC paper (He et al. 2022)", "paper-elic2022_mse.json", "w128_T"),
             ("ELIC paper (He et al. 2022)", "paper-elic2022_mse.json", "bmshj2018")]
    pairs += [("ELIC paper (He et al. 2022)", "paper-elic2022_mse.json", f"w{w}_T") for w in (32, 64)]
    for label, f, test in pairs:
        if test not in curves:
            continue
        ref = load(f)
        t = curves[test]
        try:
            lo, hi = bdrate.overlap(ref["psnr-rgb"], [p["psnr"] for p in t])
            v = bdrate.bd_rate(ref["bpp"], ref["psnr-rgb"], [p["bpp"] for p in t], [p["psnr"] for p in t])
            rng = f"{lo:.2f}-{hi:.2f}"
            if hi - lo < MIN_OVERLAP_DB:
                v, rng = "", f"{rng} (overlap < {MIN_OVERLAP_DB} dB: not reported)"
        except ValueError as e:  # no overlap (e.g. W32 never reaches ELIC's lowest PSNR)
            v, rng = "", f"no overlap: {e}"
        rows.append({"check": f"{test} vs {label} (PSNR BD-rate)", "ours_bpp": "", "ref_bpp": "",
                     "ours_psnr": "", "ref_psnr": "", "ours_msssim_db": "",
                     "ours_msssim_db_of_mean": "", "ref_msssim_db": "",
                     "bd_rate_pct": round(v, 2) if v != "" else "", "range_db": rng})
    _write(res / "reference_check.csv", rows)
    return rows


def context_plot(res: Path, refs: Path) -> None:
    """PSNR RD plot at T with the published Balle and ELIC curves as context."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import bdrate
    curves = bdrate.load_curves("kodak")
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    load = lambda f: json.loads((refs / f).read_text())["results"]
    for f, label, style in (("paper-elic2022_mse.json", "ELIC (paper)", dict(color="purple", marker="x", linestyle=":")),
                            ("paper-bmshj2018-hyperprior.json", "Ballé 2018 (paper)", dict(color="gray", marker="", linestyle=":"))):
        r = load(f)
        ax.plot(r["bpp"], r["psnr-rgb"], label=label, linewidth=1.2, markersize=4, **style)
    if "bmshj2018" in curves:
        p = curves["bmshj2018"]
        ax.plot([q["bpp"] for q in p], [q["psnr"] for q in p], color="gray", marker="s", markersize=4,
                linewidth=1.2, label="bmshj2018 pretrained (ours eval.)")
    p = curves["jpeg"]
    ax.plot([q["bpp"] for q in p], [q["psnr"] for q in p], color="black", marker=".", linestyle="--",
            linewidth=1.2, label="JPEG 4:2:0")
    for w, c in COLORS.items():
        p = curves[f"w{w}_T"]
        ax.plot([q["bpp"] for q in p], [q["psnr"] for q in p], color=c, marker="o", markersize=4,
                linewidth=1.2, label=f"W{w} (T)")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(23.5, 37)
    ax.set_xlabel("bpp")
    ax.set_ylabel("PSNR [dB]")
    ax.set_title("kodak, reading T, with published curves")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize="x-small")
    fig.tight_layout()
    out = res / "figures" / "kodak_psnr_T_context.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


# --- qualitative crops -------------------------------------------------------------------
QUALITATIVE = {  # image -> (top, left) of a 192 x 192 crop
    "kodim23": (60, 300),   # parrots: smooth gradients and fine feather texture
    "kodim07": (140, 260),  # window and flowers: edges and texture
    "kodim19": (300, 150),  # fence and lighthouse (portrait): thin parallel structures
}
CROP = 192
TARGET_BPP = 0.33  # per method, the operating point nearest this rate is shown (JPEG's q10)


def qualitative(res: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import evaluate as ev
    images = dict(ev._load_images("kodak"))
    out_dir = res / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    methods: list[tuple[str, list[str]]] = [("JPEG", [f"jpeg_q{q}" for q in common.JPEG_QUALITIES])]
    methods += [(f"W{w} (T)", [str(res / "runs" / run_name(w, l) / "T_weights.pth.tar") for l in LAMBDAS])
                for w in WIDTHS]
    methods.append(("bmshj2018", [f"bmshj2018-q{q}" for q in range(1, 5)]))
    models = {}
    rows = []
    for name, (top, left) in QUALITATIVE.items():
        img = images[name]
        panels = [("Original", img, "")]
        for label, specs in methods:
            best = None
            for spec in specs:
                if spec.startswith("jpeg_q"):
                    data, rec = ev._jpeg_roundtrip(img, int(spec.removeprefix("jpeg_q")))
                else:
                    if spec not in models:
                        models[spec] = common.load_model(spec)[0]
                    data = ev._encode_learned(models[spec], img)
                    rec = ev._decode_learned(models[spec], data)
                bpp = 8 * len(data) / (img.shape[0] * img.shape[1])
                if best is None or abs(bpp - TARGET_BPP) < abs(best[0] - TARGET_BPP):
                    best = (bpp, rec, spec)
            bpp, rec, spec = best
            psnr, msssim_db = ev._metrics(img, rec)
            panels.append((label, rec, f"{bpp:.3f} bpp, {psnr:.2f} dB"))
            rows.append({"image": name, "method": label, "model": Path(spec).parent.name or spec,
                         "bpp": round(bpp, 4), "psnr": round(psnr, 2), "msssim_db": round(msssim_db, 2)})
        fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.75))
        for ax, (label, im, sub) in zip(axes, panels):
            ax.imshow(im[top:top + CROP, left:left + CROP], interpolation="nearest")
            ax.set_title(label + ("\n" + sub if sub else "\n"), fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        path = out_dir / f"qualitative_{name}.png"
        fig.savefig(path, dpi=200)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
        print(f"wrote {path}")
    _write(res / "qualitative.csv", rows)


# --- training curves ---------------------------------------------------------------------
def training_curves(res: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True)
    for j, lmbda in enumerate(LAMBDAS):
        for w, c in COLORS.items():
            d = res / "runs" / run_name(w, lmbda)
            log = _read_log(d / "log.csv")
            hours = [r["elapsed_s"] / 3600 for r in log]
            axes[0, j].plot(hours, [r["val_psnr"] for r in log], color=c, linewidth=1, label=f"W{w}")
            axes[1, j].plot(hours, [r["val_bpp"] for r in log], color=c, linewidth=1)
            b = _meta(d / "B_weights.pth.tar")
            if w != 128:  # W128's B is its T
                axes[0, j].axvline(b["elapsed_s"] / 3600, color=c, linestyle=":", linewidth=0.8)
            for prev, r in zip(log, log[1:]):  # LR halvings
                if r["lr"] < prev["lr"]:
                    axes[0, j].plot(r["elapsed_s"] / 3600, r["val_psnr"], marker="v", color=c, markersize=5)
        axes[0, j].set_title(f"λ = {lmbda}")
        axes[0, j].set_ylim(bottom=max(axes[0, j].get_ylim()[0], 20))
        axes[1, j].set_xlabel("training hours (excl. validation)")
        for ax in axes[:, j]:
            ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("val PSNR [dB]")
    axes[1, 0].set_ylabel("val bpp (entropy estimate)")
    axes[0, 0].legend(fontsize="small")
    fig.suptitle("DIV2K validation crops (100 × 512²) every 5,000 iterations; dotted: B reached; ▼: LR halved",
                 fontsize=9)
    fig.tight_layout()
    out = res / "figures" / "training_curves.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--data-dir", type=Path, default=common.DATA_DIR, help="folder holding kodak/")
    p.add_argument("--refs", type=Path, help="CompressAI's results/image/kodak folder")
    p.add_argument("--only", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    args = p.parse_args()
    res = args.results_dir.resolve()
    common.RESULTS_DIR, common.DATA_DIR = res, args.data_dir.resolve()  # evaluate/bdrate read these
    torch.manual_seed(0)
    if "training" in args.only:
        training_summary(res)
    if "rd" in args.only:
        rd_tables(res)
    if "complexity" in args.only:
        complexity(res)
    if "reference" in args.only and args.refs:
        reference_check(res, args.refs)
        context_plot(res, args.refs)
    if "curves" in args.only:
        training_curves(res)
    if "qualitative" in args.only:
        qualitative(res)
    if "decode" in args.only:  # last: timing should run on an otherwise idle CPU
        decode_time(res)


if __name__ == "__main__":
    main()
