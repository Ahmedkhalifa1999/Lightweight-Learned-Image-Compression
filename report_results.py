"""Report results that evaluate.py, bdrate.py and plots.py do not produce. OWNER: Ahmed.

    python report_results.py --results-dir ../results --data-dir ../data --refs refs

Reads <results-dir>/runs/<run>/ (log.csv and the *_weights.pth.tar files) and the per-image
CSVs in <results-dir>/kodak/ and <results-dir>/tecnick/ (from evaluate.py), and writes into
<results-dir>/:

    training_summary.csv   per run of every variant: iterations and training hours at B and T,
                           r_w and its drift within the variant, LR halvings, convergence,
                           validation numbers at T, GPU clock (one row per run)
    rd_points_<dataset>.csv  each model's averages (bpp, PSNR, MS-SSIM dB), Kodak and Tecnick
    bdrate_<dataset>.csv   bdrate.bd_tables() with the quality range of each BD-rate
    complexity.csv         per variant: parameters, encoder/decoder kMAC/pixel (Kodak size)
    bdrate_vs_kmac_<dataset>_<metric>.csv  per variant at T: BD-rate against one anchor over
                           one quality range, and decoder kMAC/pixel; plus the pretrained
                           models over the part of that range they reach (see tradeoff())
    decode_time.csv        per model: CPU decode time per Kodak image, entropy-estimated vs
                           real bpp
    index_saving.csv       one model per variant: decode time with CompressAI's computation
                           of the scale-table indexes against one bucketize (see index_saving())
    reference_check.csv    our JPEG and pretrained curves against CompressAI's published
                           results, and BD-rates against the Balle and ELIC papers
    qualitative.csv        bpp and quality of every crop in the qualitative figures
    figures/training_curves.pdf (width sweep), figures/training_curves_ablation.pdf,
    figures/kodak_psnr_T_context.pdf, figures/qualitative_*.png,
    figures/bdrate_vs_kmac_<dataset>_<metric>.pdf

Sections can be run alone with --only (e.g. --only complexity decode).

Complexity: MACs of Conv2d at output resolution, ConvTranspose2d at input resolution (each
input pixel is multiplied into a k x k x C_out kernel), and GDN/IGDN as a 1 x 1 convolution
(C x C per pixel); activations, entropy coding and additions are not counted. kMAC/pixel =
MACs / (H x W) of the input image, for a 768 x 512 Kodak image.

Decode time: CPU at 4 threads (see decode_time() for why not torch's default), entropy
decoding included (the bytes -> image path of evaluate.py). The models are interleaved: in
each of 5 rounds, every Kodak image is decoded by every model in turn (see decode_time() for
why). A model's time is the median over the rounds of its mean over the last 18 images; as
in ELIC, the first 6 are warm-up. B and T models of a variant have the same architecture, so
only T is timed.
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
from PIL import Image

import common
from common import LAMBDAS, VARIANTS, build_model, run_name
from plots import COLORS, LABELS, MARKERS
from train import LR

SECTIONS = ("training", "rd", "complexity", "tradeoff", "decode", "indexes", "reference",
            "qualitative", "curves")
DATASETS = ("kodak", "tecnick")
WARMUP_IMAGES = 6
KODAK_HW = (512, 768)
# Width sweep, the curves of the context plot.
WIDTH_SWEEP = ("w32", "w64", "w96", "w128")
# Training-curve figures: (file stem, title, variants). W64 is in both, as the ablation's base.
TRAINING_FIGURES = (("training_curves", "Width sweep", ("w32", "w64", "w96", "w128")),
                    ("training_curves_ablation", "Ablation around W64",
                     ("w64", "w64m48", "w64m192", "t64")))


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
    """One row per run of every variant: B and T readings, throughput, LR schedule,
    convergence. Runs without B and T weights yet are listed as missing and left out."""
    rows = []
    missing = []
    for variant in VARIANTS:
        for lmbda in LAMBDAS:
            d = res / "runs" / run_name(variant, lmbda)
            if not all((d / f).exists() for f in ("log.csv", "B_weights.pth.tar", "T_weights.pth.tar")):
                missing.append(d.name)
                continue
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
                "run": d.name, "variant": variant, "lmbda": lmbda,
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
    # Throughput drift against the other runs of the same variant; over 10% is flagged.
    if not rows:
        raise FileNotFoundError(f"no run in {res / 'runs'} has its log.csv, B and T weights")
    groups = {v: [r for r in rows if r["variant"] == v] for v in VARIANTS}
    for group in groups.values():
        mean = np.mean([r["it_per_s"] for r in group]) if group else math.nan
        for r in group:
            r["it_per_s_drift_pct"] = round(100 * (r["it_per_s"] / mean - 1), 2)
    _write(res / "training_summary.csv", rows)
    total_h = sum(r["T_hours"] for r in rows)
    if groups["w128"]:
        print(f"  B = mean of the W128 iterations at T = "
              f"{np.mean([r['T_iterations'] for r in groups['w128']]):.0f}")
    print(f"  summed training time of the {len(rows)} runs: {total_h:.2f} GPU-h")
    for variant, g in groups.items():
        if not g:
            continue
        drift = max(abs(r["it_per_s_drift_pct"]) for r in g)
        print(f"  {variant:<8} r_w = {np.mean([r['it_per_s'] for r in g]):.2f} it/s, "
              f"time to B = {np.mean([r['B_hours'] for r in g]):.2f} h, "
              f"max drift {drift:.1f}%{'  (> 10%: check this variant)' if drift > 10 else ''}")
    if missing:
        print(f"  missing (no log.csv, B or T weights): {', '.join(missing)}")
    return rows


# --- RD points and BD-rates --------------------------------------------------------------
def rd_tables(res: Path) -> None:
    """rd_points_<dataset>.csv and bdrate_<dataset>.csv for Kodak and Tecnick. A dataset
    without per-image CSVs yet is skipped."""
    import bdrate
    for dataset in DATASETS:
        try:
            curves = bdrate.load_curves(dataset)
        except FileNotFoundError as e:
            print(f"  skipped {dataset}: {e}")
            continue
        _write(res / f"rd_points_{dataset}.csv",
               [{"curve": name, **p} for name, pts in curves.items() for p in pts])
        _write(res / f"bdrate_{dataset}.csv", bdrate.bd_tables(dataset))


# --- complexity --------------------------------------------------------------------------
def _macs(module: torch.nn.Module, x: torch.Tensor, gdn: bool = True) -> int:
    """MACs of one forward pass of module on x (see the module docstring for the rules).
    gdn=False counts the convolutions only."""
    total = 0

    def conv(m, inp, out):
        nonlocal total
        if isinstance(m, torch.nn.ConvTranspose2d):  # at input resolution
            h, w = inp[0].shape[-2:]
            total += h * w * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, torch.nn.Conv2d):
            h, w = out.shape[-2:]
            total += h * w * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, GDN) and gdn:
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
    """One row per variant: parameters and kMAC/pixel, each model built with build_model()."""
    h, w = KODAK_HW
    rows = []
    for variant, (n, m, _) in VARIANTS.items():
        model = build_model(variant).eval()
        x = torch.zeros(1, 3, h, w)
        y = model.g_a(x)
        z = model.h_a(torch.abs(y))
        count = lambda mod: sum(p.numel() for p in mod.parameters())
        macs = {"g_a": _macs(model.g_a, x), "h_a": _macs(model.h_a, torch.abs(y)),
                "h_s": _macs(model.h_s, z), "g_s": _macs(model.g_s, y)}
        rows.append({
            "variant": variant, "N": n, "M": m,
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


# --- BD-rate against decoder complexity --------------------------------------------------
TRADEOFF_ANCHOR = "jpeg"
# Shared y-range of the trade-off figures (bits needed, % of the anchor's), so that the
# Kodak and Tecnick panels have the same scale; used only if every point fits.
TRADEOFF_YLIM = (40.0, 55.0)


def tradeoff(res: Path, dataset: str = "kodak", metric: str = "psnr",
             anchor: str = TRADEOFF_ANCHOR) -> list[dict]:
    """BD-rate against decoder kMAC/pixel, one point per variant at T, as in Yang et al. (2023).

    The figure plots 100 + BD-rate, the bits needed as a percentage of the anchor's, and joins
    the width sweep with a line; the quality range is given in the report's caption.

    Every BD-rate is against the same anchor curve and averaged over the same quality range: the
    range shared by the anchor and all the variants' T curves. The BD-rates of
    bdrate_<dataset>.csv each cover their own pair's overlap (W32 stops at 29.1 dB on Kodak), so
    they cannot be compared with each other as they are. kMAC/pixel is complexity.csv's
    kmac_per_px_decoder (g_s + h_s). Variants without a T curve are left out.

    The CSV also has a row for the pretrained models ("bmshj2018", W128's architecture), not
    plotted: their curve starts at a higher quality than the T curves, so their BD-rate
    covers only the part of the range their curve reaches (its own range_lo and range_hi).
    BD-rates and ranges are written unrounded, as in bdrate_<dataset>.csv.

    Writes bdrate_vs_kmac_<dataset>_<metric>.csv and figures/bdrate_vs_kmac_<dataset>_<metric>.pdf.

    Raises:
        FileNotFoundError: complexity.csv or results/<dataset>/ is missing.
        ValueError: The anchor has no curve, or the curves share no quality range.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import bdrate
    path = res / "complexity.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the complexity section first")
    with open(path, newline="") as fp:
        kmac = {r["variant"]: float(r["kmac_per_px_decoder"]) for r in csv.DictReader(fp)}
    curves = bdrate.load_curves(dataset)
    if anchor not in curves:
        raise ValueError(f"no {anchor!r} curve in results/{dataset}/")
    variants = [v for v in VARIANTS if f"{v}_T" in curves and v in kmac]
    if not variants:
        print(f"  skipped {dataset} {metric}: no variant has a T curve")
        return []
    shared = [curves[anchor]] + [curves[f"{v}_T"] for v in variants]
    lo = max(min(p[metric] for p in pts) for pts in shared)
    hi = min(max(p[metric] for p in pts) for pts in shared)
    if not hi > lo:
        raise ValueError(f"the {anchor} and T curves share no {metric} range ({lo:.2f} > {hi:.2f})")
    a = curves[anchor]
    rows = []
    for v in variants:
        t = curves[f"{v}_T"]
        value = bdrate.bd_rate([p["bpp"] for p in a], [p[metric] for p in a],
                               [p["bpp"] for p in t], [p[metric] for p in t], rng=(lo, hi))
        rows.append({"variant": v, "reading": "T", "kmac_per_px_decoder": kmac[v],
                     "anchor": anchor, "metric": metric, "bd_rate": value,
                     "range_lo": lo, "range_hi": hi})
    pre = curves.get("bmshj2018")
    if pre and "w128" in kmac:  # the pretrained models, over the part of the range they reach
        p_lo = max(lo, min(p[metric] for p in pre))
        p_hi = min(hi, max(p[metric] for p in pre))
        if p_hi > p_lo:
            value = bdrate.bd_rate([p["bpp"] for p in a], [p[metric] for p in a],
                                   [p["bpp"] for p in pre], [p[metric] for p in pre],
                                   rng=(p_lo, p_hi))
            rows.append({"variant": "bmshj2018", "reading": "", "kmac_per_px_decoder": kmac["w128"],
                         "anchor": anchor, "metric": metric, "bd_rate": value,
                         "range_lo": p_lo, "range_hi": p_hi})
    stem = f"bdrate_vs_kmac_{dataset}_{metric}"
    _write(res / f"{stem}.csv", rows)

    anchor_label = {"jpeg": "JPEG 4:2:0", "bmshj2018": "bmshj2018 (pretrained)"}.get(
        anchor, LABELS.get(anchor.partition("_")[0], anchor))
    # Plotted as bits needed relative to the anchor (100 + BD-rate), so every value is positive
    # and lower is better; the width sweep is joined by a line to show the trend with cost.
    fig, ax = plt.subplots(figsize=(5, 4))
    plotted = {r["variant"]: r for r in rows if r["variant"] in VARIANTS}
    sweep = [plotted[v] for v in WIDTH_SWEEP if v in plotted]
    ax.plot([r["kmac_per_px_decoder"] for r in sweep], [100 + r["bd_rate"] for r in sweep],
            color="0.6", linewidth=1, zorder=1)
    for v, r in plotted.items():
        ax.plot(r["kmac_per_px_decoder"], 100 + r["bd_rate"], linestyle="", marker=MARKERS[v],
                color=COLORS[v], markersize=7, label=LABELS[v], zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("decoder kMAC/pixel ($g_s + h_s$)")
    ax.set_ylabel(f"bits needed, % of {anchor_label}'s (lower is better)")
    ys = [100 + r["bd_rate"] for r in plotted.values()]
    if TRADEOFF_YLIM[0] <= min(ys) and max(ys) <= TRADEOFF_YLIM[1]:
        ax.set_ylim(*TRADEOFF_YLIM)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize="small", loc="upper center", ncol=2)
    fig.tight_layout()
    out = res / "figures" / f"{stem}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return rows


# --- decode time and entropy estimate ----------------------------------------------------
TIMING_THREADS = 4
TIMING_ROUNDS = 5


def decode_time(res: Path, threads: int = TIMING_THREADS, rounds: int = TIMING_ROUNDS) -> list[dict]:
    """Decode time per Kodak image at a fixed CPU thread count (one row per model).

    Times the T checkpoints of every variant and the pretrained models; checkpoints not
    downloaded yet are skipped. Each image is encoded once per model (not timed). Then, in
    each of `rounds` rounds, every image is decoded by every model in turn, the model that
    goes first rotating from image to image. A model's time in a round is its mean over the
    last 18 images (the first 6 are warm-up, as in ELIC); its decode_ms is the median over
    the rounds, and decode_ms_rounds lists the round means.

    Why interleaved: the laptop's speed drifts by up to ~50% for a minute or so at a time,
    even with turbo boost off (probably Windows moving the VM's threads between P- and
    E-cores). Timed one after another, each model got whatever speed the laptop had during
    its turn: W64-M48 measured 104 ms in one run and 66-68 ms a few minutes later.
    Interleaved, every model gets the same share of the slow and fast periods, and the
    median discards rounds that a slow period hit.

    The thread count is fixed, and kept within the laptop's 6 P-cores (Core Ultra 7 255H:
    6 P + 8 E + 2 LP-E cores, 16 vCPUs under WSL). torch's default, one thread per vCPU,
    oversubscribes the machine: whenever another process runs, one thread is descheduled and
    the rest spin at every barrier, which hits CompressAI's many small entropy-model
    operations hardest. W128 decode measured 1040 ms at 16 threads vs 180-198 ms at 6-14
    (before evaluate.py replaced GaussianConditional.build_indexes, 63 passes over the scale
    tensor, with one bucketize).
    """
    import evaluate as ev
    images = ev._load_images("kodak")
    specs = [res / "runs" / run_name(v, l) / "T_weights.pth.tar" for v in VARIANTS for l in LAMBDAS]
    missing = [p.parent.name for p in specs if not p.exists()]
    specs = [str(p) for p in specs if p.exists()]
    specs += [f"bmshj2018-q{q}" for q in range(1, len(LAMBDAS) + 1)]
    if missing:
        print(f"  skipped (no T_weights.pth.tar): {', '.join(missing)}")
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
               platform.processor())
    torch.set_num_threads(threads)
    # Encode every image once per model, and record the real and entropy-estimated rates.
    models, infos, streams, real, est = [], [], [], [], []
    for spec in specs:
        model, info = common.load_model(spec)
        data, r, e = [], [], []
        for _, img in images:
            data.append(ev._encode_learned(model, img))
            h, w = img.shape[:2]
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div(255)
            x = torch.nn.functional.pad(x, ev._padding(h, w))
            with torch.inference_mode():
                lik = model(x)["likelihoods"]
            e.append(float(sum(-torch.log2(l).sum() for l in lik.values())) / (h * w))
            r.append(8 * len(data[-1]) / (h * w))
        models.append(model)
        infos.append(info)
        streams.append(data)
        real.append(r)
        est.append(e)
    # Decode: every image with every model in turn, in each round.
    n = len(models)
    times = np.zeros((rounds, len(images), n))  # seconds
    for rnd in range(rounds):
        t_round = time.perf_counter()
        for i in range(len(images)):
            first = (rnd * len(images) + i) % n  # rotates, so no model always follows the same one
            for k in [*range(first, n), *range(first)]:
                t = time.perf_counter()
                ev._decode_learned(models[k], streams[k][i])
                times[rnd, i, k] = time.perf_counter() - t
        print(f"  round {rnd + 1}/{rounds} took {time.perf_counter() - t_round:.0f} s", flush=True)
    per_round = 1e3 * times[:, WARMUP_IMAGES:, :].mean(axis=1)  # (rounds, models), ms
    rows = []
    for k, info in enumerate(infos):
        rows.append({
            # The pretrained models have W128's architecture.
            "model_id": info["model_id"], "variant": info["variant"] or "w128",
            "lmbda": info["lmbda"],
            "decode_ms": round(float(np.median(per_round[:, k])), 1),
            "decode_ms_rounds": " ".join(f"{v:.1f}" for v in per_round[:, k]),
            "bpp_real": round(np.mean(real[k]), 4), "bpp_entropy_estimate": round(np.mean(est[k]), 4),
            "real_vs_estimate_pct": round(100 * (np.mean(real[k]) / np.mean(est[k]) - 1), 2),
            "cpu": cpu, "threads": threads, "rounds": rounds,
            "images_timed": len(images) - WARMUP_IMAGES,
        })
        print(f"  {threads:>2} thr {info['model_id']:<17} decode {rows[-1]['decode_ms']:7.1f} ms "
              f"(rounds {rows[-1]['decode_ms_rounds']})  bpp real {rows[-1]['bpp_real']:.4f} "
              f"est {rows[-1]['bpp_entropy_estimate']:.4f}")
    _write(res / "decode_time.csv", rows)
    return rows


# --- scale-table indexes: CompressAI's build_indexes() against one bucketize ------------
INDEX_LAMBDA = 0.0067


def index_saving(res: Path, threads: int = TIMING_THREADS, rounds: int = TIMING_ROUNDS,
                 lmbda: float = INDEX_LAMBDA) -> list[dict]:
    """Decode time with CompressAI's own decoding (GaussianConditional.build_indexes(), one
    pass over the scale tensor per scale-table entry) against evaluate.py's (one bucketize).

    One model per variant, its T checkpoint at lmbda, and the pretrained model of the same
    lambda. Same protocol as decode_time(): each image is encoded once; in each round, every
    image is decoded by every model in turn, with the two versions back to back in
    alternating order; per model and version, the median over the rounds of the mean over the
    last 18 images. The two versions must decode the same pixels.

    Writes index_saving.csv.
    """
    import evaluate as ev
    versions = {"compressai": ev._decompress_compressai, "bucketize": ev._decompress}
    images = ev._load_images("kodak")
    specs = [res / "runs" / run_name(v, lmbda) / "T_weights.pth.tar" for v in VARIANTS]
    specs = [str(p) for p in specs if p.exists()]
    specs.append(f"bmshj2018-q{LAMBDAS.index(lmbda) + 1}")
    torch.set_num_threads(threads)
    models, infos, streams = [], [], []
    for spec in specs:
        model, info = common.load_model(spec)
        models.append(model)
        infos.append(info)
        streams.append([ev._encode_learned(model, img) for _, img in images])
    n = len(models)
    times = {v: np.zeros((rounds, len(images), n)) for v in versions}  # seconds
    for rnd in range(rounds):
        for i in range(len(images)):
            first = (rnd * len(images) + i) % n  # rotates, as in decode_time()
            for k in [*range(first, n), *range(first)]:
                order = list(versions) if (rnd + i + k) % 2 == 0 else list(versions)[::-1]
                out = {}
                for v in order:
                    t = time.perf_counter()
                    out[v] = ev._decode_learned(models[k], streams[k][i], decompress=versions[v])
                    times[v][rnd, i, k] = time.perf_counter() - t
                if not np.array_equal(out["compressai"], out["bucketize"]):
                    raise RuntimeError(f"{infos[k]['model_id']}: the two versions decode "
                                       f"image {i} differently")
        print(f"  round {rnd + 1}/{rounds}", flush=True)
    median = {v: np.median(1e3 * t[:, WARMUP_IMAGES:, :].mean(axis=1), axis=0)
              for v, t in times.items()}
    rows = []
    for k, info in enumerate(infos):
        a, b = float(median["compressai"][k]), float(median["bucketize"][k])
        rows.append({"model_id": info["model_id"], "variant": info["variant"] or "w128",
                     "decode_ms_compressai": round(a, 1), "decode_ms_bucketize": round(b, 1),
                     "saving_pct": round(100 * (1 - b / a), 1), "bit_exact": True,
                     "threads": threads, "rounds": rounds,
                     "images_timed": len(images) - WARMUP_IMAGES})
        print(f"  {info['model_id']:<17} CompressAI {a:6.1f} ms  bucketize {b:6.1f} ms  "
              f"saving {rows[-1]['saving_pct']:4.1f}%")
    _write(res / "index_saving.csv", rows)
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
    pairs += [("ELIC paper (He et al. 2022)", "paper-elic2022_mse.json", f"{v}_T")
              for v in VARIANTS if v != "w128"]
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
    for v in WIDTH_SWEEP:
        if f"{v}_T" not in curves:
            continue
        p = curves[f"{v}_T"]
        ax.plot([q["bpp"] for q in p], [q["psnr"] for q in p], color=COLORS[v], marker=MARKERS[v],
                markersize=4, linewidth=1.2, label=f"{LABELS[v]} (T)")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(23.5, 37)
    ax.set_xlabel("bpp")
    ax.set_ylabel("PSNR [dB]")
    ax.set_title("Kodak: after T, with published curves")
    ax.grid(True, alpha=0.3)
    # Below the axes, as in plots.py: inside, it would hide part of the JPEG curve.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3,
              fontsize="x-small", frameon=False)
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
# Variants shown, in panel order: the width sweep, with the tapered decoder next to W64.
QUALITATIVE_VARIANTS = ("w32", "w64", "t64", "w96", "w128")
# Failure cases: figure stem -> (image, (top, left) of the crop, caption). The target rate is
# set in qualitative(). Check the crops visually when the checkpoints are in.
FAILURE_CASES = {
    # W32 at its highest lambda, where its quality saturates (29.1 dB on Kodak). The other
    # methods are at their nearest operating point, not at the same rate (on kodim01 the wider
    # models' nearest points use more bits than W32's), so each panel title gives its rate.
    "failure_w32_top_rate": ("kodim01", (150, 280),
                             "W32 at its highest rate; the other methods at the nearest rate"),
    # Low rate on fine texture: the learned codecs smooth it away, JPEG blocks it.
    "failure_texture": ("kodim13", (250, 100), "Fine texture at a low rate"),
}
# Target of the texture case. On kodim13 the learned codecs' lowest operating points are
# 0.23-0.25 bpp and JPEG cannot go below 0.29 bpp (quality 5), so 0.25 bpp shows every method
# at its lowest rate. A target near 0.3 would move W32 to its second point (0.32 bpp).
TEXTURE_BPP = 0.25


def qualitative(res: Path) -> None:
    """Crops of each method at the rate nearest a target, one figure per image of QUALITATIVE
    and per FAILURE_CASES entry. Variants whose T checkpoints are missing are left out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import evaluate as ev
    images = dict(ev._load_images("kodak"))
    out_dir = res / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    methods: list[tuple[str, list[str]]] = [("JPEG", [f"jpeg_q{q}" for q in common.JPEG_QUALITIES])]
    for v in QUALITATIVE_VARIANTS:
        specs = [res / "runs" / run_name(v, l) / "T_weights.pth.tar" for l in LAMBDAS]
        if all(p.exists() for p in specs):
            methods.append((f"{LABELS[v]} (T)", [str(p) for p in specs]))
        else:
            print(f"  qualitative: {LABELS[v]} left out (T checkpoints missing)")
    methods.append(("bmshj2018", [f"bmshj2018-q{q}" for q in range(1, 5)]))
    models = {}

    def code(spec: str, img: np.ndarray) -> tuple[float, np.ndarray]:
        """(bpp, reconstruction) of img with spec, through the real bitstream."""
        if spec.startswith("jpeg_q"):
            data, rec = ev._jpeg_roundtrip(img, int(spec.removeprefix("jpeg_q")))
        else:
            if spec not in models:
                models[spec] = common.load_model(spec)[0]
            data = ev._encode_learned(models[spec], img)
            rec = ev._decode_learned(models[spec], data)
        return 8 * len(data) / (img.shape[0] * img.shape[1]), rec

    # figure stem -> (image, crop, target bpp, caption)
    figures = {f"qualitative_{name}": (name, crop, TARGET_BPP, "")
               for name, crop in QUALITATIVE.items()}
    name, crop, caption = FAILURE_CASES["failure_w32_top_rate"]
    w32_top = res / "runs" / run_name("w32", max(LAMBDAS)) / "T_weights.pth.tar"
    if w32_top.exists():
        figures[f"qualitative_failure_w32_top_rate_{name}"] = (
            name, crop, code(str(w32_top), images[name])[0], caption)
    name, crop, caption = FAILURE_CASES["failure_texture"]
    figures[f"qualitative_failure_texture_{name}"] = (name, crop, TEXTURE_BPP, caption)

    rows = []
    for stem, (name, (top, left), target, caption) in figures.items():
        img = images[name]
        panels = [("Original", img, "")]
        for label, specs in methods:
            best = None
            for spec in specs:
                bpp, rec = code(spec, img)
                if best is None or abs(bpp - target) < abs(best[0] - target):
                    best = (bpp, rec, spec)
            bpp, rec, spec = best
            psnr, msssim_db = ev._metrics(img, rec)
            panels.append((label, rec, f"{bpp:.3f} bpp, {psnr:.2f} dB"))
            rows.append({"figure": stem, "image": name, "method": label,
                         "model": Path(spec).parent.name or spec, "target_bpp": round(target, 4),
                         "bpp": round(bpp, 4), "psnr": round(psnr, 2), "msssim_db": round(msssim_db, 2)})
        fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.75 + 0.25 * bool(caption)))
        for ax, (label, im, sub) in zip(axes, panels):
            ax.imshow(im[top:top + CROP, left:left + CROP], interpolation="nearest")
            ax.set_title(label + ("\n" + sub if sub else "\n"), fontsize=8)
            ax.axis("off")
        if caption:
            fig.suptitle(f"{caption} ({name}, target {target:.3f} bpp)", fontsize=9)
        fig.tight_layout()
        path = out_dir / f"{stem}.png"
        fig.savefig(path, dpi=200)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
        print(f"wrote {path}")
    _write(res / "qualitative.csv", rows)


# --- training curves ---------------------------------------------------------------------
def training_curves(res: Path) -> None:
    """Validation PSNR and bpp against training hours, one figure per TRAINING_FIGURES entry.
    Runs without a log.csv yet are left out; a figure with none of its runs is not written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for stem, title, variants in TRAINING_FIGURES:
        logs = {(v, l): res / "runs" / run_name(v, l) for v in variants for l in LAMBDAS}
        logs = {k: d for k, d in logs.items() if (d / "log.csv").exists()}
        if not logs:
            print(f"skipped {stem}: none of its runs has a log.csv")
            continue
        fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True)
        for j, lmbda in enumerate(LAMBDAS):
            for v in variants:
                if (v, lmbda) not in logs:
                    continue
                d, c = logs[v, lmbda], COLORS[v]
                log = _read_log(d / "log.csv")
                hours = [r["elapsed_s"] / 3600 for r in log]
                axes[0, j].plot(hours, [r["val_psnr"] for r in log], color=c, linewidth=1, label=LABELS[v])
                axes[1, j].plot(hours, [r["val_bpp"] for r in log], color=c, linewidth=1)
                if v != "w128" and (d / "B_weights.pth.tar").exists():  # W128's B is its T
                    b = _meta(d / "B_weights.pth.tar")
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
        # Legend from every panel, so a variant missing at the first lambda is still listed.
        handles = {h.get_label(): h for ax in axes[0] for h in ax.get_lines()
                   if not h.get_label().startswith("_")}
        axes[0, 0].legend([handles[LABELS[v]] for v in variants if LABELS[v] in handles],
                          [LABELS[v] for v in variants if LABELS[v] in handles], fontsize="small")
        fig.suptitle(f"{title}: DIV2K validation crops (100 × 512²) every 5,000 iterations; "
                     f"dotted: B reached; ▼: LR halved", fontsize=9)
        fig.tight_layout()
        out = res / "figures" / f"{stem}.pdf"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        fig.savefig(out.with_suffix(".png"), dpi=150)
        plt.close(fig)
        print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--data-dir", type=Path, default=common.DATA_DIR, help="folder holding kodak/")
    p.add_argument("--refs", type=Path, help="folder with the CompressAI reference JSONs (refs/)")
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
    if "tradeoff" in args.only:
        for dataset in DATASETS:
            if not any((res / dataset).glob("*.csv")):
                print(f"  tradeoff: skipped {dataset} (no per-image CSVs)")
                continue
            for metric in ("psnr", "msssim_db"):
                tradeoff(res, dataset, metric)
    if "reference" in args.only and args.refs:
        reference_check(res, args.refs)
        context_plot(res, args.refs)
    if "curves" in args.only:
        training_curves(res)
    if "qualitative" in args.only:
        qualitative(res)
    if "decode" in args.only:  # last: timing should run on an otherwise idle CPU
        decode_time(res)
    if "indexes" in args.only:
        index_saving(res)


if __name__ == "__main__":
    main()
