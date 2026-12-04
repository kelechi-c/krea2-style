"""zero-training neuron audit of krea 2's style path (picture -> qwen3-vl taps -> text_fusion -> txt_in), lora loaded.

question: are the neurons on the style path already split into style neurons and content neurons, before any sae?

  prereg            local: print the pre-registered definition (also written into config.json by `extract`)
  stage             pod: models, judges, crossed dataset images
  extract           pod: per-image neuron statistics of the crossed set and 8k megastyle images, refit default space
  analyze           pod: eta squared, permutation nulls, random-direction control, plan for the causal check
  causal            pod: mean-ablate content-clean neurons on the raw-token path, render and score
  atlas             pod: top-activating 9-image grids of the best layer's cleanest neurons
"""
from __future__ import annotations

import gc
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import colab_krea2_sref_build as b  # noqa: E402
import colab_krea2_sref_showcase as sh  # noqa: E402
from chameleon import neuron_audit as na  # noqa: E402

IN, OUT = Path("/content/inputs_audit"), Path("/content/out/audit")
MEGA_REPO, MEGA_SHARD, MEGA_ROWS = "tencent/MegaStyle-1.4M", "train-00012.parquet", 8000
LAYERS = ("lw0", "lw1", "rf0", "rf1", "tin_h")  # neuron layers (privileged basis candidates)
CONTROL = "tin_out"  # txt_in output coordinates: not a privileged basis
HEAD = LAYERS + (CONTROL,)
BATCH, PERMS_CROSSED, PERMS_MEGA, ABLATE_CAP = 32, 500, 200, 500
DECODE_THREADS = 8
STYLES = b.PROBE
SAVE_MEGA_EVERY = 4  # per-token txt_in output of every 4th megastyle image (2000) plus all crossed images
Row = dict[str, Any]


def prereg() -> Row:
    """The definition of a clean neuron and every analysis choice, fixed before any result exists."""
    return dict(
        statistic="per-image mean over the 96 image-pad tokens (x 12 taps in the layerwise blocks), fp32",
        layers=dict(lw0="text_fusion layerwise block 0 swiglu hidden (6912), act(gate)*up before down",
                    lw1="text_fusion layerwise block 1 swiglu hidden", rf0="refiner block 0 swiglu hidden",
                    rf1="refiner block 1 swiglu hidden", tin_h="txt_in gelu hidden (6144, input of linear_2)",
                    tin_out="txt_in output (6144), non-privileged control"),
        crossed_set="tensorkelechi/krea2-style-refs v3 manifest (959 rows, all labelled); the two-way analysis uses the "
                    "rows whose subject occurs at least twice (the 128 single-image subjects add nothing to a subject "
                    "effect)",
        two_way="sequential sums of squares of an additive style + subject model, as fractions of total variance: "
                "eta_style (subject removed first) and eta_subject (style removed first); chance is about "
                "(levels - 1) / (n - 1), always reported with the permutation null mean",
        permutations=dict(crossed=PERMS_CROSSED, megastyle=PERMS_MEGA, scheme="style labels shuffled inside each "
                          "subject, subject labels inside each style; megastyle: all labels shuffled"),
        multiple_testing="max-statistic: a neuron is significant when its eta squared exceeds the 1 - alpha "
                         "quantile of the per-permutation maximum over the layer's neurons (alpha .01, family-wise "
                         "within the layer); adjusted p = (1 + #perms with max >= observed) / (perms + 1). a literal "
                         "bonferroni at .01 / (neurons in the layer) cannot be reached with this many permutations",
        active="a neuron is active on an image when its largest |activation| over the image tokens is at least 10% of "
               "its own largest such value over the dataset; density = share of images on which it is active",
        clean=dict(alive="density >= 0.02", style_clean="alive, eta_style significant (p_adj < .01) and eta_style - "
                   "eta_subject >= .15", content_clean="alive, eta_subject significant and eta_subject - eta_style "
                   ">= .15", mixed="alive and neither of the two", dead="density < 0.02",
                   variant="the same with the null mean of each factor subtracted before the margin (reported "
                           "beside the literal rule: chance is higher for style than for subject, so the literal rule "
                           "favours style-clean)"),
        megastyle=f"first {MEGA_ROWS} rows of {MEGA_REPO} {MEGA_SHARD} (1000 styles x 8), style labels only: one-way "
                  "eta squared, same null and activity rules, significant = p_adj < .01",
        control="per layer, as many random unit directions (i.i.d. gaussian columns, normalised) as neurons, applied "
                "to the same per-image mean statistic (the mean commutes with a rotation, the max does not); compare "
                "quantiles, excess kurtosis and the share beyond the neuron family-wise threshold; density does not "
                "apply to directions",
        best_layer="most (style_clean + content_clean) neurons among the five neuron layers",
        causal="layer = best layer if it has >= 10 content-clean neurons, else the layer with most content-clean "
               f"neurons; at most {ABLATE_CAP} (largest eta_subject - eta_style); if none exist at all: the top 50 by "
               "that margin, labelled fallback. ablation = replace with the dataset mean (separate means for image and "
               "non-image tokens), raw-token path, tokens injected without the 64-d projection at scale 1, same "
               "settings as the showcase, 4 locked styles x 2 prompts, same number of random neurons (3 draws)")


def say(message: str) -> None:
    """Timestamped progress."""
    sh.say(message)


# ---- data ----------------------------------------------------------------------------------------------------------


def crossed_rows() -> list[Row]:
    """The v3 manifest rows."""
    return b.metadata(IN)


def stage() -> None:
    """Models and judges (the showcase stage) plus the dataset images of the crossed set."""
    from huggingface_hub import snapshot_download

    sh.stage()
    token = Path("/hf/token").read_text().strip()
    rows = crossed_rows()
    snapshot_download(b.DATA, revision=b.DATA_REV, allow_patterns=[r["file_name"] for r in rows], token=token,
                      cache_dir=b.HUB, repo_type="dataset")
    say(f"stage crossed images done ({len(rows)})")


def read_mega() -> list[tuple[str, bytes]]:
    """(style key, jpeg bytes) of the first MEGA_ROWS rows of the shard, read by range requests."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=Path("/hf/token").read_text().strip())
    out: list[tuple[str, bytes]] = []
    with fs.open(f"datasets/{MEGA_REPO}/{MEGA_SHARD}", "rb") as handle:
        for batch in pq.ParquetFile(handle).iter_batches(batch_size=500, columns=["id", "image"]):
            for key, image in zip(batch.column("id").to_pylist(), batch.column("image").to_pylist(), strict=True):
                out.append((key.split("_")[0], image["bytes"]))
            if len(out) >= MEGA_ROWS:
                break
    return out[:MEGA_ROWS]


# ---- capture -------------------------------------------------------------------------------------------------------


def reduce(x: Any, mask: Any) -> dict[str, Any]:
    """Per-image statistics of activations x [b, 108, (taps,) h]: mean / max / min over image tokens, mean over the rest."""
    img, rest = x[:, mask].flatten(1, -2).float(), x[:, ~mask].flatten(1, -2).float()
    return dict(mean=img.mean(1), max=img.amax(1), min=img.amin(1), rest=rest.mean(1))


def fill_values(x: Any, mask: Any, taps: bool) -> Any:
    """x viewed as [b, 108, taps, h] (taps = 1 when the layer has no tap axis)."""
    n = 108
    return x.reshape(-1, n, x.shape[1] if taps else 1, x.shape[-1])


def hooked(dit: Any) -> dict[str, Any]:
    """The modules whose inputs are the neurons (pre-hook) and the txt_in module (output)."""
    fusion = dit.text_fusion
    return dict(lw0=fusion.layerwise_blocks[0].ff.down, lw1=fusion.layerwise_blocks[1].ff.down,
                rf0=fusion.refiner_blocks[0].ff.down, rf1=fusion.refiner_blocks[1].ff.down, tin_h=dit.txt_in.linear_2)


@contextmanager
def capture(dit: Any, mask: Any, sink: dict[str, Any]) -> Any:
    """Fill sink[name] with reduce() of each neuron layer during forward calls."""
    handles = []

    def make(name: str) -> Any:
        def hook(_: Any, args: Any) -> None:
            x = args[0]
            sink[name] = reduce(fill_values(x, mask, name.startswith("lw")), mask)
        return hook

    for name, module in hooked(dit).items():
        handles.append(module.register_forward_pre_hook(make(name)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def ablating(dit: Any, mask: Any, layer: str, index: Any, img_mean: Any, rest_mean: Any) -> Any:
    """Replace neurons `index` of one layer with dataset means (image / non-image tokens) in the style forward."""
    import torch

    fill = torch.where(mask[:, None], img_mean[index][None], rest_mean[index][None])  # [108, k]

    def hook(_: Any, args: Any) -> Any:
        x = args[0]
        v = fill_values(x, mask, layer.startswith("lw")).clone()
        v[..., index] = fill[None, :, None, :].to(v.dtype)
        return (v.reshape(x.shape),) + tuple(args[1:])

    handle = hooked_module(dit, layer).register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def hooked_module(dit: Any, layer: str) -> Any:
    """The module whose input holds the layer's neurons."""
    return hooked(dit)[layer]


def image_mask(pipe: Any, image: Any) -> Any:
    """[108] bool: which of the tokens after the stripped prefix are image pads."""
    import torch
    from PIL import Image
    from chameleon import krea2_sref as ks

    im = image.convert("RGB").resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)
    ids = pipe.vl_processor(text=[ks.PICTURE], images=[pixels], return_tensors="pt", do_rescale=False)["input_ids"][0]
    pad = pipe._vl_processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    mask = (ids == pad)[ks.PREFIX:]
    if mask.shape[0] != 108 or int(mask.sum()) != 96:
        raise RuntimeError(f"unexpected image-pad layout: {mask.shape} {int(mask.sum())}")
    return mask


def vl_inputs(pipe: Any, pics: list[Any], pool: Any) -> dict[str, Any]:
    """CPU side of a batched picture read: decode / resize in threads, one processor call (same template, no padding)."""
    import torch
    from PIL import Image
    from chameleon import krea2_sref as ks

    def pixels(load: Any) -> Any:
        im = load().convert("RGB").resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)

    images = list(pool.map(pixels, pics))
    return dict(pipe.vl_processor(text=[ks.PICTURE] * len(images), images=images, return_tensors="pt",
                                  do_rescale=False))


def vl_states(pipe: Any, inputs: dict[str, Any]) -> Any:
    """GPU side: Qwen3-VL taps [b, 108, 12, 2560] for a processed batch (as ks.picture_states, batched)."""
    from chameleon import krea2_sref as ks

    return ks.picture_states_batch(pipe, inputs)


def check_batched(pipe: Any, states: Any, pic: Any) -> float:
    """Relative max difference between the batched read of a picture and the one-picture path (bf16 tolerance)."""
    from chameleon import krea2_sref as ks

    single = ks.picture_states(pipe, pic).float()
    diff = float((states.float() - single).abs().max() / single.abs().max().clamp_min(1e-6))
    if diff > 0.05:
        raise RuntimeError(f"batched qwen3-vl read differs from the single path: rel max diff {diff:.4f}")
    return diff


def load_models(with_encoder: bool = True) -> tuple[Any, Any]:
    """Pipeline (text encoder on gpu) with the dit and the ostris lora enabled."""
    import torch
    from chameleon import krea2_sref as ks
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    turbo = str(sh.snapshot("krea/Krea-2-Turbo", sh.TURBO_REV))
    processor = str(sh.snapshot("Qwen/Qwen3-VL-4B-Instruct", sh.PROCESSOR_REV))
    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    if not with_encoder:
        pipe.text_encoder = None
    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights("/content/inputs/adapters/krea2_style_reference.safetensors", adapter_name="ostris")
    dit.enable_adapters()
    return pipe, dit


# ---- extract -------------------------------------------------------------------------------------------------------


def extract() -> None:
    """Stream every image through the style path once: neuron statistics, per-token output, running style sums."""
    import torch
    from PIL import Image
    from chameleon import krea2_sref as ks

    torch.backends.cuda.matmul.allow_tf32 = True
    gpu = torch.cuda.get_device_properties(0)
    config = dict(prereg=prereg(), platform="runpod", gpu=gpu.name, model="krea/Krea-2-Turbo",
                  model_revision=sh.TURBO_REV, raw_revision_encoder_vae=sh.RAW_REV, ostris_revision=sh.OSTRIS_REV,
                  processor_revision=sh.PROCESSOR_REV, dataset=b.DATA, dataset_revision=b.DATA_REV,
                  megastyle=f"{MEGA_REPO} {MEGA_SHARD} first {MEGA_ROWS} rows (revision: see mega_revision)",
                  dtype="bf16 model, fp32 statistics", permutations_crossed=PERMS_CROSSED,
                  permutations_megastyle=PERMS_MEGA, ablate_cap=ABLATE_CAP,
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  module_sha256=sha256(Path(na.__file__).read_bytes()).hexdigest(),
                  packages={n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "numpy")})
    sh.write(OUT / "config.json", config)

    rows = crossed_rows()
    data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
    held_styles = {r["style_id"] for r in rows if r["split"] == "eval"}
    mega = read_mega()
    say(f"read {len(mega)} megastyle rows")
    mega_styles = sorted({s for s, _ in mega})
    held_mega = set(np.random.default_rng(0).permutation(mega_styles)[:100].tolist())

    jobs: list[Row] = [dict(set="crossed", key=r["image_id"], style=r["style_id"], subject=r["subject_id"],
                            load=lambda p=data / r["file_name"]: Image.open(p).convert("RGB"),
                            held=r["style_id"] in held_styles, keep=True) for r in rows]
    jobs += [dict(set="mega", key=f"mega{i}", style=f"mega_{s}", subject="", load=lambda x=x: Image.open(io.BytesIO(x)).convert("RGB"),
                  held=s in held_mega, keep=i % SAVE_MEGA_EVERY == 0) for i, (s, x) in enumerate(mega)]

    pipe, dit = load_models()
    mask = image_mask(pipe, jobs[0]["load"]())
    say(f"image tokens {int(mask.sum())} of {len(mask)}; peak gib {torch.cuda.max_memory_allocated() / 2**30:.1f}")
    mask_cuda = mask.cuda()
    names = {s: [j for j in jobs if j["set"] == s] for s in ("crossed", "mega")}
    store: dict[str, dict[str, dict[str, list[Any]]]] = {
        s: {n: {k: [] for k in ("mean", "max", "min", "rest")} for n in HEAD} for s in names}
    OUT.mkdir(parents=True, exist_ok=True)
    kept = {"crossed": len(names["crossed"]), "mega": sum(j["keep"] for j in names["mega"])}
    tokens_out = {s: np.lib.format.open_memmap(OUT / f"tokens_{s}.npy", mode="w+", dtype=np.float16,
                                               shape=(kept[s], 108, ks.DIM)) for s in names}
    cursor = dict.fromkeys(names, 0)
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    held_x: list[np.ndarray] = []
    held_labels: list[str] = []
    begin = time()
    chunks = [jobs[i:i + BATCH] for i in range(0, len(jobs), BATCH)]
    timing = dict(wait=0.0, vlm=0.0, fusion=0.0, host=0.0)
    with ThreadPoolExecutor(DECODE_THREADS) as pool, ThreadPoolExecutor(1) as ahead, torch.inference_mode():
        pending = ahead.submit(vl_inputs, pipe, [j["load"] for j in chunks[0]], pool)
        for c, chunk in enumerate(chunks):
            t0 = time()
            inputs = pending.result()
            if c + 1 < len(chunks):  # the next batch is decoded and processed while this one runs on the gpu
                pending = ahead.submit(vl_inputs, pipe, [j["load"] for j in chunks[c + 1]], pool)
            t1 = time()
            states = vl_states(pipe, inputs)
            if c == 0:
                say(f"batched vs single qwen3-vl read: rel max diff {check_batched(pipe, states[0], chunk[0]['load']()):.5f}")
            torch.cuda.synchronize()
            t2 = time()
            sink: dict[str, Any] = {}
            with capture(dit, mask_cuda, sink):
                tokens = ks.style_tokens(dit, states)  # [b, 108, 6144] fp32
            sink[CONTROL] = reduce(tokens, mask_cuda)
            host = {n: torch.stack(list(v.values())).cpu().numpy() for n, v in sink.items()}  # [4 stats, b, d]
            flat = tokens.cpu().numpy()  # one transfer per batch; also the source of the kept fp16 tokens
            t3 = time()
            stats = tuple(sink[HEAD[0]])
            for j_set in names:
                pick = [k for k, j in enumerate(chunk) if j["set"] == j_set]
                if not pick:
                    continue
                for n in HEAD:
                    for a, stat in enumerate(stats):
                        store[j_set][n][stat].append(host[n][a][pick])
                keep = [k for k in pick if chunk[k]["keep"]]
                if keep:
                    start = cursor[j_set]
                    tokens_out[j_set][start:start + len(keep)] = flat[keep].astype(np.float16)
                    cursor[j_set] += len(keep)
            flat = flat.reshape(len(chunk), -1)
            for k, j in enumerate(chunk):
                if j["held"]:
                    held_x.append(flat[k].copy())
                    held_labels.append(j["style"])
                else:
                    sums[j["style"]] = sums.get(j["style"], 0) + flat[k]
                    counts[j["style"]] = counts.get(j["style"], 0) + 1
            t4 = time()
            for key, value in zip(timing, (t1 - t0, t2 - t1, t3 - t2, t4 - t3), strict=True):
                timing[key] += value
            if c < 3 or c % 5 == 0:
                done = sum(len(x) for x in chunks[:c + 1])
                say(f"extract {done}/{len(jobs)} {time() - begin:.0f}s {done / (time() - begin):.1f} img/s (cumulative "
                    + " ".join(f"{k} {v:.0f}s" for k, v in timing.items()) + ")")
    peak = torch.cuda.max_memory_allocated() / 2**30
    for t in tokens_out.values():
        t.flush()
    for s, rows_s in names.items():
        arrays = {f"{n}__{stat}": np.concatenate(v).astype(np.float32 if stat == "mean" else np.float16)
                  for n in HEAD for stat, v in store[s][n].items()}
        np.savez(OUT / f"stats_{s}.npz", **arrays)
        sh.write(OUT / f"labels_{s}.json", dict(
            image=[j["key"] for j in rows_s], style=[j["style"] for j in rows_s], subject=[j["subject"] for j in rows_s],
            kept_tokens=[j["key"] for j in rows_s if j["keep"]]))
    say("neuron statistics saved")
    sh.write(OUT / "extract_receipt.json", dict(peak_allocated_gib=peak, wall_s=time() - begin, gpu=gpu.name,
                                                images=len(jobs), batch=BATCH, timing_s=timing))
    del pipe, dit
    gc.collect()
    torch.cuda.empty_cache()
    refit(sums, counts, np.stack(held_x), held_labels)
    say("extract done")


def refit(sums: dict[str, np.ndarray], counts: dict[str, int], held_x: np.ndarray, held_labels: list[str]) -> None:
    """Default code space refit on the style-grouped set: new npz plus participation ratio and held-out stats."""
    from chameleon import krea2_sref as ks

    labels = sorted(sums)
    means = np.stack([(sums[s] / counts[s]).astype(np.float32) for s in labels])
    unit = ks.fit_centroid(means, labels)  # one row per style: identical to fitting on every image
    default = ks.calibrate(unit, ks.CODE_NORM)
    values = ks.pca(means).values
    top = values[:ks.COORDS]
    z_held = (held_x - unit.mean) @ unit.basis.T
    offsets = held_x - unit.mean
    sizes = [ks.size_of(unit, ks.code_coords(unit, c)) for c in range(1000)]
    ks.save_space(default, OUT / "space", "default")
    sh.write(OUT / "space/refit_stats.json", dict(
        fit_styles=len(labels), fit_images=int(sum(counts.values())), held_styles=len(set(held_labels)),
        held_images=len(held_labels), sd=[float(v) for v in unit.sd],
        participation_ratio_top64=float(top.sum() ** 2 / (top ** 2).sum()),
        participation_ratio_all=float(values.sum() ** 2 / (values ** 2).sum()),
        variance_share_top64=float(top.sum() / values.sum()),
        variance_share_cumulative={str(k): float(values[:k].sum() / values.sum()) for k in (1, 4, 8, 15, 30, 64)},
        style_size=unit.style_size, code_norm_median_at_strength_1=float(np.median(sizes)),
        strength_at_1x=default.strength, orthonormality_error=float(np.abs(unit.gram - np.eye(ks.COORDS)).max()),
        held_between_within=ks.within_between(z_held, held_labels),
        held_reconstruction_r2=float(1 - ((offsets - z_held @ unit.basis) ** 2).sum() / (offsets ** 2).sum()),
        v2_reference="docs/notes.md 2026-12-04 chameleon-k2 --sref v2 (219 train styles from 883 images)"))


# ---- analyze -------------------------------------------------------------------------------------------------------


def load_stats(name: str) -> tuple[dict[str, np.ndarray], Row]:
    """Per-layer arrays [n, d] of one image set and its labels."""
    z = np.load(OUT / f"stats_{name}.npz")
    return {k: z[k] for k in z.files}, json.loads((OUT / f"labels_{name}.json").read_text())


def verdict_table(v: na.Verdict) -> Row:
    """Counts and fractions of a verdict."""
    return na.fractions(v) | dict(counts={k: int(getattr(v, k).sum()) for k in ("style_clean", "content_clean", "mixed",
                                                                                 "dead")})


def analyze() -> None:
    """Scores, nulls, verdicts, random-direction control and the plan for the causal check."""
    import torch

    device = "cuda" if torch.cuda.is_available() else None  # permutation nulls and rotations
    say(f"analysis device {device}")
    cross, lab = load_stats("crossed")
    mega, mlab = load_stats("mega")
    style, subject = np.asarray(lab["style"]), np.asarray(lab["subject"])
    seen = {s: int((subject == s).sum()) for s in set(subject)}
    keep = np.array([seen[s] >= 2 for s in subject])
    say(f"crossed rows {len(keep)}, two-way rows {int(keep.sum())}, styles {len(set(style[keep]))}, "
        f"subjects {len(set(subject[keep]))}")
    means = {n: cross[f"{n}__mean"][keep] for n in HEAD}
    t = time()
    nulls = na.two_way_null(means, style[keep], subject[keep], PERMS_CROSSED, seed=0, device=device)
    say(f"crossed nulls {time() - t:.0f}s")
    mstyle = np.asarray(mlab["style"])
    sizes = np.unique(mstyle, return_counts=True)[1]
    balanced = sizes.min() == sizes.max()
    mega_mean = {n: mega[f"{n}__mean"] for n in HEAD}
    mega_null = na.one_way_null(mega_mean, mstyle, PERMS_MEGA, seed=1, device=device)
    say(f"megastyle nulls {time() - t:.0f}s (groups {len(sizes)}, sizes {sizes.min()}..{sizes.max()}, balanced {balanced})")

    rng_seed = 10
    report: Row = dict(rows=dict(crossed=len(keep), two_way=int(keep.sum()), styles=len(set(style[keep])),
                                 subjects=len(set(subject[keep])), megastyle=len(mstyle),
                                 megastyle_styles=len(sizes)), layers={})
    arrays: dict[str, np.ndarray] = {}
    plan: Row = {}
    best = (None, -1)
    for n in HEAD:
        es, ec = nulls[n]["style"], nulls[n]["subject"]
        dens = na.density(cross[f"{n}__max"], cross[f"{n}__min"])
        dens_m = na.density(mega[f"{n}__max"], mega[f"{n}__min"])
        v = na.classify(dens, es.observed, ec.observed, es.p_adj, ec.p_adj)
        va = na.classify(dens, es.observed, ec.observed, es.p_adj, ec.p_adj, shift=(es.null_mean, ec.null_mean))
        mg = mega_null[n]
        mega_sig = (dens_m >= na.DENSITY) & (mg.p_adj < na.ALPHA)
        d = means[n].shape[1]
        rot = na.random_directions(d, d, seed=rng_seed)
        rs, rc = na.two_way(na.rotate(means[n], rot, device), style[keep], subject[keep])
        rm = na.one_way(na.rotate(mega_mean[n], rot, device), mstyle)
        margin = es.observed - ec.observed
        rmargin = rs - rc
        entry: Row = dict(
            neurons=d, null_mean_style=es.null_mean, null_mean_subject=ec.null_mean, null_mean_mega=mg.null_mean,
            threshold_style=es.threshold, threshold_subject=ec.threshold, threshold_mega=mg.threshold,
            eta=dict(style=na.tail_stats(es.observed), subject=na.tail_stats(ec.observed),
                     mega=na.tail_stats(mg.observed), margin=na.tail_stats(margin)),
            density=dict(crossed_alive=float((dens >= na.DENSITY).mean()), mega_alive=float((dens_m >= na.DENSITY).mean())),
            significant=dict(style=int(((es.p_adj < na.ALPHA)).sum()), subject=int((ec.p_adj < na.ALPHA).sum()),
                             mega=int((mg.p_adj < na.ALPHA).sum()), mega_alive=int(mega_sig.sum())),
            verdict=verdict_table(v), verdict_chance_adjusted=verdict_table(va),
            random=dict(eta=dict(style=na.tail_stats(rs), subject=na.tail_stats(rc), mega=na.tail_stats(rm),
                                 margin=na.tail_stats(rmargin)),
                        beyond_neuron_threshold=dict(style=float((rs >= es.threshold).mean()),
                                                     subject=float((rc >= ec.threshold).mean()),
                                                     mega=float((rm >= mg.threshold).mean())),
                        margin_beyond=float((np.abs(rmargin) >= na.MARGIN).mean())),
            neurons_beyond_own_threshold=dict(style=float((es.observed >= es.threshold).mean()),
                                              subject=float((ec.observed >= ec.threshold).mean()),
                                              mega=float((mg.observed >= mg.threshold).mean()),
                                              margin_beyond=float((np.abs(margin) >= na.MARGIN).mean())))
        report["layers"][n] = entry
        arrays |= {f"{n}__eta_style": es.observed, f"{n}__eta_subject": ec.observed, f"{n}__p_style": es.p_adj,
                   f"{n}__p_subject": ec.p_adj, f"{n}__density": dens, f"{n}__eta_mega": mg.observed,
                   f"{n}__p_mega": mg.p_adj, f"{n}__density_mega": dens_m, f"{n}__rand_style": rs,
                   f"{n}__rand_subject": rc, f"{n}__rand_mega": rm}
        if n in LAYERS:
            total = int(v.style_clean.sum() + v.content_clean.sum())
            plan[n] = dict(clean=total, content_clean=int(v.content_clean.sum()),
                           margin=(ec.observed - es.observed))
            if total > best[1]:
                best = (n, total)
        say(f"{n}: style-clean {int(v.style_clean.sum())} content-clean {int(v.content_clean.sum())} "
            f"mixed {int(v.mixed.sum())} dead {int(v.dead.sum())} of {d}; null mean {es.null_mean:.3f}/{ec.null_mean:.3f}"
            f"; thresholds {es.threshold:.3f}/{ec.threshold:.3f}")
    best_layer = best[0]
    pick = best_layer if plan[best_layer]["content_clean"] >= 10 else max(LAYERS, key=lambda n: plan[n]["content_clean"])
    verdict = na.classify(arrays[f"{pick}__density"], arrays[f"{pick}__eta_style"], arrays[f"{pick}__eta_subject"],
                          arrays[f"{pick}__p_style"], arrays[f"{pick}__p_subject"])
    margin = plan[pick]["margin"]
    chosen = np.flatnonzero(verdict.content_clean)
    fallback = len(chosen) == 0
    chosen = np.argsort(-margin)[:50] if fallback else chosen[np.argsort(-margin[chosen])][:ABLATE_CAP]
    report["best_layer"] = best_layer
    report["causal_plan"] = dict(layer=pick, k=int(len(chosen)), fallback=fallback, neurons=[int(i) for i in chosen])
    np.savez(OUT / "analysis.npz", **arrays)
    sh.write(OUT / "analysis.json", report)
    say(f"best layer {best_layer}; causal layer {pick} with {len(chosen)} neurons (fallback {fallback})")


# ---- causal --------------------------------------------------------------------------------------------------------


def causal() -> None:
    """Mean-ablate the planned neurons on the raw-token path for 4 locked styles x 2 prompts and score."""
    import torch
    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges

    torch.backends.cuda.matmul.allow_tf32 = True
    plan = json.loads((OUT / "analysis.json").read_text())["causal_plan"]
    layer = plan["layer"]
    locked = {c["style"]: c for c in json.loads((IN / "cases.json").read_text())["locked12"]}
    extra, extra_seed = b.PROMPTS["lighthouse"]
    spec = [dict(name=f"{s}__{k}", style=s, prompt=k, caption=cap, seed=seed)
            for s in STYLES for k, cap, seed in (("locked", locked[s]["caption"], locked[s]["seed"]),
                                                 ("lighthouse", extra, extra_seed))]
    z, lab = load_stats("crossed")
    img_mean = torch.from_numpy(z[f"{layer}__mean"].mean(0)).cuda()
    rest_mean = torch.from_numpy(z[f"{layer}__rest"].astype(np.float32).mean(0)).cuda()
    d = z[f"{layer}__mean"].shape[1]
    index = torch.tensor(plan["neurons"], device="cuda")
    rng = np.random.default_rng(5)
    random_sets = [torch.tensor(np.sort(rng.choice(d, len(index), replace=False)), device="cuda") for _ in range(3)]
    arms = {"none": None, "content": index} | {f"random{i + 1}": r for i, r in enumerate(random_sets)}

    refs = {s: b.rgb(IN / "refs" / f"{s}.png") for s in STYLES}
    pipe, dit = load_models()
    mask = image_mask(pipe, refs[STYLES[0]]).cuda()
    with torch.inference_mode():
        states = {s: ks.picture_states(pipe, im) for s, im in refs.items()}
        text = {r["name"]: tuple(t.cpu() for t in pipe.encode_prompt(r["caption"], None, 1, 512, torch.device("cuda")))
                for r in spec}
        blocks: dict[str, dict[str, Any]] = {}
        for arm, idx in arms.items():
            for s in STYLES:
                if idx is None:
                    tokens = ks.style_tokens(dit, states[s][None])[0]
                else:
                    with ablating(dit, mask, layer, idx, img_mean, rest_mean):
                        tokens = ks.style_tokens(dit, states[s][None])[0]
                blocks.setdefault(arm, {})[s] = ks.StyleBlock(tokens.cpu().numpy(), 0.0)
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()

    cuda = torch.device("cuda")
    records: list[Row] = []
    for arm in arms:
        for r in spec:
            path = OUT / "causal" / arm / f"{r['name']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            embeds, m = (t.to(cuda) for t in text[r["name"]])
            torch.cuda.synchronize()
            begin = time()
            image = ks.sample(pipe, embeds, m, r["seed"], blocks[arm][r["style"]], sh.SIZE, sh.STEPS)
            torch.cuda.synchronize()
            image.save(path)
            records.append(r | dict(arm=arm, path=str(path.relative_to(OUT)), latency_s=time() - begin))
            say(f"render {arm} {r['name']}")
    sh.write(OUT / "causal_records.json", records)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges = Judges()
    images = [b.rgb(OUT / r["path"]) for r in records]
    emb = {j: judges.embed(j, images, bs=8) for j in ("csd", "dino")}
    ref_emb = {j: dict(zip(STYLES, judges.embed(j, [refs[s] for s in STYLES], bs=8), strict=True)) for j in emb}
    clip, caps = judges.embed("clip", images, bs=8), judges.text([r["caption"] for r in records])
    base = {r["name"]: i for i, r in enumerate(records) if r["arm"] == "none"}
    for i, r in enumerate(records):
        r["clip_t"] = float(clip[i] @ caps[i])
        for j in emb:
            r[j] = float(emb[j][i] @ ref_emb[j][r["style"]])
            r[f"{j}_to_none"] = float(emb[j][i] @ emb[j][base[r["name"]]])
    table = {arm: {k: mean(r[k] for r in records if r["arm"] == arm)
                   for k in ("csd", "dino", "clip_t", "csd_to_none", "dino_to_none")} for arm in arms}
    table["random_mean"] = {k: mean(table[f"random{i}"][k] for i in (1, 2, 3)) for k in table["none"]}
    sh.write(OUT / "causal_records.json", records)
    sh.write(OUT / "causal.json", dict(layer=layer, k=len(plan["neurons"]), fallback=plan["fallback"], arms=table,
                                       settings="raw tokens at scale 1, loosen 0, 768 px, 8 steps, guidance 0"))
    say(f"causal {json.dumps(table)}")
    say("causal done")


ATLAS_NEURONS, ATLAS_TILE, ATLAS_COLUMNS = 30, 112, 6


def atlas(folder: Path = OUT) -> None:
    """Top-activating 3 x 3 image grids of the 30 most style-clean and 30 most content-clean neurons of the best layer.

    ranked by the pre-registered margin; images are the 9 crossed-set pictures with the largest per-image mean
    activation. writes atlas_<layer>.jpg and atlas_<layer>.md (style / subject of each grid image).
    """
    from PIL import Image, ImageDraw, ImageFont

    report = json.loads((folder / "analysis.json").read_text())
    layer = report["best_layer"]
    z = np.load(folder / "analysis.npz")
    stats, lab = load_stats("crossed")
    rows = {r["image_id"]: r for r in crossed_rows()}
    data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
    v = na.classify(z[f"{layer}__density"], z[f"{layer}__eta_style"], z[f"{layer}__eta_subject"],
                    z[f"{layer}__p_style"], z[f"{layer}__p_subject"])
    margin = z[f"{layer}__eta_style"] - z[f"{layer}__eta_subject"]
    picks = {"style-clean": np.flatnonzero(v.style_clean)[np.argsort(-margin[v.style_clean])][:ATLAS_NEURONS],
             "content-clean": np.flatnonzero(v.content_clean)[np.argsort(margin[v.content_clean])][:ATLAS_NEURONS]}
    mean = stats[f"{layer}__mean"]
    font = ImageFont.load_default(size=13)
    cell, text = 3 * ATLAS_TILE + 8, 34
    per = -(-ATLAS_NEURONS // ATLAS_COLUMNS)
    width, height = ATLAS_COLUMNS * (cell + 12) + 24, 2 * (per * (cell + text + 12) + 40) + 24
    sheet = Image.new("RGB", (width, height), (246, 242, 234))
    draw = ImageDraw.Draw(sheet)
    md = [f"# atlas of layer {layer}", "", "grids are the 9 crossed-set images with the largest per-image mean activation "
          "(row by row, strongest first). eta = eta squared of style / subject; label = style_id | subject_id.", ""]
    y0 = 12
    for kind, neurons in picks.items():
        draw.text((12, y0), f"{layer}: top {len(neurons)} {kind} neurons by margin", font=ImageFont.load_default(size=20),
                  fill=(38, 34, 30))
        md += [f"## {kind}", ""]
        for k, n in enumerate(neurons):
            top = np.argsort(-mean[:, n])[:9]
            col, row = k % ATLAS_COLUMNS, k // ATLAS_COLUMNS
            x, y = 12 + col * (cell + 12), y0 + 34 + row * (cell + text + 12)
            for j, i in enumerate(top):
                with Image.open(data / rows[lab["image"][i]]["file_name"]) as im:
                    tile = im.convert("RGB").resize((ATLAS_TILE, ATLAS_TILE), Image.Resampling.LANCZOS)
                sheet.paste(tile, (x + (j % 3) * (ATLAS_TILE + 4), y + (j // 3) * (ATLAS_TILE + 4)))
            draw.text((x, y + cell), f"n{n}  eta style {z[f'{layer}__eta_style'][n]:.2f} subject "
                      f"{z[f'{layer}__eta_subject'][n]:.2f}", font=font, fill=(38, 34, 30))
            draw.text((x, y + cell + 16), f"density {z[f'{layer}__density'][n]:.2f}", font=font, fill=(112, 104, 94))
            md.append(f"- n{n} (eta style {z[f'{layer}__eta_style'][n]:.3f}, subject {z[f'{layer}__eta_subject'][n]:.3f}, "
                      f"density {z[f'{layer}__density'][n]:.2f}): " + "; ".join(
                          f"{lab['style'][i]} | {lab['subject'][i]}" for i in top))
        md.append("")
        y0 += per * (cell + text + 12) + 40
    sheet.save(folder / f"atlas_{layer}.jpg", quality=85, optimize=True)
    (folder / f"atlas_{layer}.md").write_text("\n".join(md) + "\n")
    say(f"atlas written for {layer}: {sheet.size}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prereg":
        print(json.dumps(prereg(), indent=2))
    elif cmd == "atlas":
        atlas()
    else:
        {"stage": stage, "extract": extract, "analyze": analyze, "causal": causal}[cmd]()
