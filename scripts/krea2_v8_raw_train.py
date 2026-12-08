"""Krea-2 v8: rank-32 style-reference lora on the undistilled krea-2-raw with the qwen v5 recipe, training only.

data: the 786 gated pairs of the qwen v5 set (manifest from the cache repo, kept list from the v5 gate receipt; mj sampled
at 0.5x, moodboards capped by the gates), v5's native small buckets and aspect buckets near 768. flow matching only (no
adain), 512 px reference only (v5 augmentation: shrink 0.85-1.0 + pad + flip, qwen3-vl and vae see the same pixels), 15%
no-reference and 10% empty-caption, logit-normal mean +0.15 before raw's per-resolution shift. the step count is set from
the measured speed so that training ends before the job deadline; checkpoints go to a private hub repo during the run.
the model, forward, lora hooks and key layout are those of scripts/krea2_turbo_lora_v5.py (v7), so eval code loads it.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parent / "src", HERE.parent / "runs/krea2_textenc/upstream"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.append(str(extra))

import krea2_turbo_lora_v5 as v5  # noqa: E402 - model setup, forward, lora hooks, hub commit

RUN = "krea2_v8_raw"
OUT_REPO, OUT_TYPE = "tensorkelechi/chameleon-private-eval", "dataset"  # private: trained partly on private moodboards
CACHE_REPO, DATA_DIR = "tensorkelechi/chameleon-krea2-cache", "qwen_v5/dataset"
GATES = "qwen_v5_train/gates.json"  # in OUT_REPO
MANIFEST_SHA = "36a7f2fec282c52b6cdefa74cb62ce5b19194759a433062dedc154ec28dcedc5"
PAIRS = 786
ADAPTER = "krea2_raw_lora_v8.safetensors"
FULL, EMPTY, NOREF = v5.FULL, v5.EMPTY, v5.NOREF
ASPECTS: tuple[float, ...] = (0.42, 0.5, 0.5625, 2 / 3, 0.75, 0.846, 1.0, 1.182, 4 / 3, 1.5, 16 / 9, 2.0, 2.4)
SMALL: dict[str, tuple[int, int]] = {"mj": (320, 480), "moodboard": (352, 512)}  # (width, height), as qwen v5
DEV = "cuda"  # the cpu dry run points this at cpu
say = v5.say


@dc.dataclass(frozen=True)
class Config:
    """Training settings, written next to the outputs. the fields from train_repo down are read by the v7 helpers."""

    seed: int = 12081209
    steps: int = 800  # the target; replaced after the speed measurement
    min_steps: int = 300
    round_to: int = 50
    eff_batch: int = 8
    lr: float = 1e-4
    lr_final: float = 1e-5
    warmup: int = 40
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    rank: int = 32
    alpha: int = 32
    adain_weight: float = 0.0  # recorded only: v8 trains flow matching alone
    ref_px: int = 512
    ref_scale: tuple[float, float] = (0.85, 1.0)
    empty_caption_dropout: float = 0.10
    ref_dropout: float = 0.15
    logit_mean: float = 0.15
    logit_std: float = 1.0
    tiers: tuple[int, ...] = (768, 640, 512)
    mj_copies: int = 1  # per double epoch; every other source gets 2
    save_every: int = 150
    measure_at: int = 10  # steps 3..measure_at are timed
    speed_margin: float = 1.05
    final_reserve_s: float = 90.0  # last checkpoint save + push
    train_repo: str = v5.RAW
    dynamic_shift: bool = True
    t_shift_mu: float = 1.15
    ref_sizes: tuple[int, ...] = (512,)
    inference_steps: int = 28
    grad_ckpt: bool = False
    compile: bool = False


@dc.dataclass(frozen=True)
class Sample:
    """One training sample: pair index, dropout mode, slot inside its step (seeds the augmentation)."""

    pair: int
    mode: int
    slot: int


@dc.dataclass(frozen=True)
class Data:
    """What training reads: gated pairs, captions, reference pictures, target latents and their (width, height)."""

    pairs: list[dict]
    captions: dict[str, str]
    ims: dict[str, Any]
    latents: dict[str, Any]
    sizes: dict[str, tuple[int, int]]  # target id -> (width, height)


# ---- data --------------------------------------------------------------------------------------------------------


def gated(manifest: dict, gates: dict, sha: str) -> tuple[list[dict], dict[str, dict]]:
    """The pairs the v5 startup gates kept, and the images they use."""
    if sha != MANIFEST_SHA or gates["key"]["manifest"] != sha:
        raise RuntimeError(f"manifest {sha[:12]} does not match the v5 gate receipt")
    keep = {(a, b) for a, b in gates["kept"]}
    pairs = [p for p in manifest["pairs"] if (p["ref"], p["target"]) in keep]
    if len(pairs) != PAIRS:
        raise RuntimeError(f"expected {PAIRS} gated pairs, found {len(pairs)}")
    used = {p[k] for p in pairs for k in ("ref", "target")}
    return pairs, {i["id"]: i for i in manifest["images"] if i["id"] in used}


def load_dataset() -> tuple[list[dict], dict[str, dict], dict[str, str]]:
    """(gated pairs, images by id, captions by id) from the hub."""
    from huggingface_hub import hf_hub_download

    def get(repo: str, name: str) -> bytes:
        return Path(hf_hub_download(repo, name, repo_type="dataset")).read_bytes()

    raw = get(CACHE_REPO, f"{DATA_DIR}/manifest.json")
    pairs, images = gated(json.loads(raw), json.loads(get(OUT_REPO, GATES)), hashlib.sha256(raw).hexdigest())
    caps = json.loads(get(CACHE_REPO, f"{DATA_DIR}/captions.json"))
    captions = {k: v["caption"] if isinstance(v, dict) else v for k, v in caps.items()}
    if missing := sorted({p["target"] for p in pairs} - set(captions)):
        raise RuntimeError(f"{len(missing)} targets without a caption, e.g. {missing[:3]}")
    return pairs, images, captions


def fetch(images: dict[str, dict]) -> dict[str, Any]:
    """Download and open every image used by a pair."""
    from huggingface_hub import hf_hub_download

    def one(img: dict) -> Any:
        return v5.rgb(hf_hub_download(img["repo"], img["file"], revision=img["rev"], repo_type="dataset"))

    with ThreadPoolExecutor(24) as pool:
        return dict(zip(images, pool.map(one, images.values()), strict=True))


def target_size(img: dict, tiers: tuple[int, ...]) -> tuple[int, int]:
    """(width, height) a target is trained at, as qwen v5: part a keeps its small bucket (mj tiles are upscaled ~1.5x into
    320x480, 341x512 moodboards ~3% into 352x512); everything else is never upscaled."""
    if img["part"] == "a":
        return SMALL[img["source"]]
    w, h = img["width"], img["height"]
    if w % 32 == 0 and h % 32 == 0 and w * h <= 1.05 * tiers[0] ** 2 and min(w, h) >= 512:
        return w, h
    ar = min(ASPECTS, key=lambda a: abs(math.log(a * h / w)))
    for tier in tiers:
        bw, bh = (round(tier * ar**0.5 / 32) * 32, round(tier / ar**0.5 / 32) * 32)
        if bw <= w and bh <= h:
            return bw, bh
    s = min(1.0, w / bw, h / bh)
    return max(32, int(bw * s // 32) * 32), max(32, int(bh * s // 32) * 32)


def grid(size: tuple[int, int]) -> tuple[int, int]:
    """Packed token grid (rows, cols) of a (width, height) bucket: 16 px per token."""
    return size[1] // 16, size[0] // 16


def fit(im: Any, size: tuple[int, int]) -> Any:
    """Center-fit rgb to (width, height) with lanczos."""
    from PIL import Image, ImageOps

    return ImageOps.fit(im.convert("RGB"), size, Image.Resampling.LANCZOS)


def augment_ref(im: Any, rng: random.Random, px: int, scale: tuple[float, float]) -> Any:
    """The eval's square center-fit, shrunk to `scale` of the canvas, padded with the border colour at a random offset,
    and mirrored half the time (qwen v5). proportions are never changed."""
    from PIL import Image, ImageStat

    base = fit(im, (px, px))
    side = round(px * rng.uniform(*scale))
    x, y = rng.randint(0, px - side), rng.randint(0, px - side)
    out = base
    if side < px:
        edges = (base.crop((0, 0, px, 1)), base.crop((0, px - 1, px, px)), base.crop((0, 0, 1, px)),
                 base.crop((px - 1, 0, px, px)))
        fill = tuple(round(sum(ImageStat.Stat(e).mean[c] for e in edges) / 4) for c in range(3))
        out = Image.new("RGB", (px, px), fill)
        out.paste(base.resize((side, side), Image.Resampling.LANCZOS), (x, y))
    return out.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else out


def composition(pairs: list[dict], images: dict[str, dict], cfg: Config) -> dict[str, Any]:
    """Counts of the pair list: per source, sampled share by source and target buckets (width x height)."""
    w = [cfg.mj_copies if p["source"] == "mj" else 2 for p in pairs]
    sizes = collections.Counter(target_size(images[p["target"]], cfg.tiers) for p in pairs)
    return dict(
        pairs=len(pairs), units=len({p["style"] for p in pairs}),
        by_source=dict(sorted(collections.Counter(p["source"] for p in pairs).items())),
        sampled_share_by_source={s: round(sum(x for x, p in zip(w, pairs) if p["source"] == s) / sum(w), 4)
                                 for s in sorted({p["source"] for p in pairs})},
        buckets={f"{a}x{b}": n for (a, b), n in sorted(sizes.items(), key=lambda kv: -kv[1])})


def schedule(pairs: Sequence[dict], cfg: Config) -> list[list[Sample]]:
    """cfg.steps steps of eff_batch samples: weighted shuffled epochs (mj once, others twice) with exact no-reference and
    empty-caption shares. any prefix is a valid shorter run."""
    rng = random.Random(cfg.seed)
    total = cfg.steps * cfg.eff_batch
    order: list[int] = []
    while len(order) < total:
        epoch = [i for i, p in enumerate(pairs) for _ in range(cfg.mj_copies if p["source"] == "mj" else 2)]
        rng.shuffle(epoch)
        order += epoch
    empty, noref = round(total * cfg.empty_caption_dropout), round(total * cfg.ref_dropout)
    modes = [EMPTY] * empty + [NOREF] * noref + [FULL] * (total - empty - noref)
    rng.shuffle(modes)
    flat = [Sample(i, m, k % cfg.eff_batch) for k, (i, m) in enumerate(zip(order[:total], modes, strict=True))]
    return [flat[a:a + cfg.eff_batch] for a in range(0, total, cfg.eff_batch)]


# ---- times, step budget ------------------------------------------------------------------------------------------


def draw_t(n: int, size: tuple[int, int], gen: Any, cfg: Config) -> Any:
    """Logit-normal times (mean shifted up), then raw's per-resolution shift of the target tokens."""
    import torch

    u = torch.randn(n, device=gen.device, generator=gen) * cfg.logit_std + cfg.logit_mean
    rows, cols = grid(size)
    return v5.shift_time(u.sigmoid(), v5.calculate_shift(rows * cols))


def t_stats(sizes: collections.Counter, cfg: Config) -> dict[str, dict]:
    """Deciles of the training time distribution per target bucket."""
    import torch

    out = {}
    for size, n in sizes.most_common():
        t = draw_t(100_000, size, torch.Generator().manual_seed(0), cfg)
        rows, cols = grid(size)
        out[f"{size[0]}x{size[1]}"] = dict(
            pairs=n, mu=round(v5.calculate_shift(rows * cols), 3),
            deciles=[round(float(x), 3) for x in torch.quantile(t, torch.linspace(0.1, 0.9, 9))],
            above_065=round(float((t > 0.65).float().mean()), 3), below_035=round(float((t < 0.35).float().mean()), 3))
    return out


def plan_steps(done: int, s_per_step: float, seconds_left: float, cfg: Config) -> int:
    """Total steps that fit: the target if there is room, else rounded down to `round_to` with the final push reserved."""
    room = int((seconds_left - cfg.final_reserve_s) / (s_per_step * cfg.speed_margin))
    total = min(cfg.steps, (done + max(0, room)) // cfg.round_to * cfg.round_to)
    return max(total, min(cfg.steps, cfg.min_steps))


def lr_at(step: int, total: int, cfg: Config) -> float:
    """Linear warmup, then cosine from lr to lr_final at `total`."""
    return v5.lr_at(step, dc.replace(cfg, steps=total))


# ---- model side --------------------------------------------------------------------------------------------------


def target_latents(env: v5.Env, pairs: list[dict], images: dict[str, dict], ims: dict[str, Any],
                   cfg: Config) -> tuple[dict[str, Any], dict[str, tuple[int, int]]]:
    """Encode every target once at its bucket size."""
    import torch

    sizes = {p["target"]: target_size(images[p["target"]], cfg.tiers) for p in pairs}
    ids = sorted(sizes)
    latents: dict[str, Any] = {}
    with torch.no_grad():
        for a in range(0, len(ids), 64):
            chunk = ids[a:a + 64]
            for i, z in zip(chunk, v5.encode_latents(env.pipe, [fit(ims[i], sizes[i]) for i in chunk]), strict=True):
                latents[i] = z
    return latents, sizes


def step_inputs(env: v5.Env, data: Data, batch: Sequence[Sample], step: int,
                cfg: Config) -> tuple[list[Any], list[Any | None]]:
    """Per sample: qwen3-vl taps [1, len, 12, 2560] and the packed reference latent [1, tokens, 64] (None without a
    reference). the reference is augmented once and both encoders see the same pixels."""
    import torch

    refs: list[Any] = [None if s.mode == NOREF else
                       augment_ref(data.ims[data.pairs[s.pair]["ref"]], random.Random(f"{cfg.seed}:{step}:{s.slot}"),
                                   cfg.ref_px, cfg.ref_scale) for s in batch]
    texts = [{FULL: v5.TRIGGER + c, EMPTY: v5.TRIGGER, NOREF: c}[s.mode]
             for s in batch for c in [data.captions[data.pairs[s.pair]["target"]]]]
    taps: list[Any] = [None] * len(batch)
    latents: list[Any] = [None] * len(batch)
    with torch.no_grad():
        for with_ref in (True, False):
            idx = [i for i, r in enumerate(refs) if (r is not None) == with_ref]
            if not idx:
                continue
            views = [v5.vl_view(env.pipe, refs[i]) for i in idx] if with_ref else None
            for i, row in zip(idx, v5.encode_taps(env.pipe, [texts[i] for i in idx], views), strict=True):
                if row.shape[1:] != (12, 2560) or not row.isfinite().all():
                    raise ValueError("invalid text features")
                taps[i] = row[None]
            if with_ref:
                for i, z in zip(idx, v5.encode_latents(env.pipe, [refs[i] for i in idx]), strict=True):
                    latents[i] = z[None].to(DEV)
    return taps, latents


def sample_loss(env: v5.Env, data: Data, s: Sample, taps: Any, ref: Any | None, gen: Any, cfg: Config) -> tuple[Any, float]:
    """FP32 flow-matching mse of one sample at its native bucket; returns it with the drawn time."""
    import torch

    target = data.pairs[s.pair]["target"]
    size = data.sizes[target]
    clean = data.latents[target][None].to(DEV)
    t = draw_t(1, size, gen, cfg)
    noise = torch.randn(clean.shape, device=DEV, generator=gen)
    x = torch.lerp(clean.float(), noise, t[:, None, None]).to(torch.bfloat16)
    pred = v5.forward(env, x, t.to(torch.bfloat16), taps, ref, cfg.ref_px, grid(size))
    return torch.nn.functional.mse_loss(pred.float(), noise - clean.float()), float(t)


def train_step(env: v5.Env, optimizer: Any, data: Data, batch: Sequence[Sample], step: int, total: int,
               cfg: Config) -> dict:
    """One optimizer step: eff_batch single-sample forward / backward passes."""
    import torch

    begin = time.monotonic()
    lr = lr_at(step, total, cfg)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    gen = torch.Generator(DEV).manual_seed(cfg.seed + step)
    taps, refs = step_inputs(env, data, batch, step, cfg)
    losses, times = [], []
    for s, text, ref in zip(batch, taps, refs, strict=True):
        loss, t = sample_loss(env, data, s, text, ref, gen, cfg)
        (loss / len(batch)).backward()
        losses.append(loss.item())
        times.append(t)
    norm = torch.nn.utils.clip_grad_norm_(env.lora.params(), cfg.grad_clip).item()
    loss_value = sum(losses) / len(losses)
    if not math.isfinite(loss_value) or not math.isfinite(norm):
        raise RuntimeError(f"invalid loss or gradient at step {step}: {loss_value} {norm}")
    optimizer.step()
    return dict(step=step, loss=loss_value, lr=lr, grad_norm=norm, step_s=time.monotonic() - begin,
                peak_gib=peak_gib(), modes=[s.mode for s in batch], t=[round(t, 3) for t in times])


def peak_gib() -> float:
    """Peak reserved gpu memory (0 on cpu)."""
    import torch

    return torch.cuda.max_memory_reserved() / 2**30 if DEV == "cuda" else 0.0


def reset_peak() -> None:
    """Restart the peak memory counter."""
    if DEV == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()


def preflight(env: v5.Env, data: Data, cfg: Config) -> dict:
    """The largest bucket with the longest caption: zero-init lora equals the bare dit, the reference changes the output,
    gradients reach a block and the text fusion, and a full backward fits in memory (raises OutOfMemoryError if not)."""
    import torch

    area = [data.sizes[p["target"]][0] * data.sizes[p["target"]][1] for p in data.pairs]
    long = max((i for i in range(len(data.pairs)) if area[i] == max(area)),
               key=lambda i: len(data.captions[data.pairs[i]["target"]]))
    batch = [Sample(long, FULL, k) for k in range(cfg.eff_batch)]
    begin = time.monotonic()
    taps, refs = step_inputs(env, data, batch, 0, cfg)
    size = data.sizes[data.pairs[long]["target"]]
    with torch.no_grad():
        x = torch.randn(data.latents[data.pairs[long]["target"]][None].shape,
                        generator=torch.Generator(DEV).manual_seed(0), device=DEV).to(torch.bfloat16)
        t = x.new_tensor([0.65])
        run = lambda ref: v5.forward(env, x, t, taps[0], ref, cfg.ref_px, grid(size)).float()  # noqa: E731
        env.lora.state["on"] = False
        stock = run(refs[0])
        env.lora.state["on"] = True
        hooked, alone = run(refs[0]), run(None)
    gap = float((hooked - stock).norm() / stock.norm())
    effect = float((hooked - alone).norm() / hooked.norm())
    if gap > 1e-5 or effect < 1e-3:
        raise RuntimeError(f"parity failed: lora gap {gap}, reference effect {effect}")
    loss, _ = sample_loss(env, data, batch[0], taps[0], refs[0], torch.Generator(DEV).manual_seed(cfg.seed), cfg)
    loss.backward()
    # up matrices of the first and last dit block and of a text-fusion block (down grads are zero while up is zero)
    probes = ("transformer_blocks.0.attn.to_q", f"transformer_blocks.{len(env.net.transformer_blocks) - 1}.attn.to_q",
              "text_fusion.layerwise_blocks.0.attn.to_q")
    grads = {n: float(env.lora.weights[env.lora.names.index(n)][1].grad.norm()) for n in probes}
    for p in env.lora.params():
        p.grad = None
    loss = loss.detach()
    if not math.isfinite(float(loss)) or not all(g > 0 for g in grads.values()):
        raise RuntimeError(f"preflight: bad loss {float(loss)} or missing gradient {grads}")
    return dict(bucket=f"{size[0]}x{size[1]}", loss=float(loss), peak_gib=round(peak_gib(), 2), seconds=round(time.monotonic() - begin, 1),
                zero_lora_relative_gap=gap, reference_relative_effect=effect, grad_norms=grads)


# ---- tracking and checkpoints ------------------------------------------------------------------------------------


def track_start(config: dict, run_id: str, out: Path) -> Any:
    """A w&b run (offline if the online init fails, None if wandb is unusable). wandb reads WANDB_API_KEY itself."""
    try:
        import wandb
    except Exception as error:  # noqa: BLE001 - logging is optional
        say(f"warning: wandb unavailable ({type(error).__name__}); not tracking")
        return None
    for mode in ("online", "offline"):
        try:
            run = wandb.init(project="chameleon", entity="tensor_airl", name=f"{RUN}_{time.strftime('%Y%m%d', time.gmtime())}",
                             id=run_id, resume="allow", config=config, dir=str(out), mode=mode,
                             settings=wandb.Settings(init_timeout=60))
            say(f"wandb {mode}: {run.url if mode == 'online' else run.dir}")
            return run
        except Exception as error:  # noqa: BLE001
            say(f"warning: wandb {mode} init failed ({type(error).__name__}: {str(error)[:200]})")
    return None


def track(run: Any, row: dict) -> None:
    """Log one step; a failure only warns."""
    if run is None:
        return
    try:
        import wandb

        counts = [0] * 10
        for t in row["t"]:
            counts[min(9, int(t * 10))] += 1
        run.log({"train/step": row["step"], "train/loss": row["loss"], "train/lr": row["lr"], "train/grad_norm": row["grad_norm"],
                 "train/s_per_step": row["step_s"], "train/peak_gib": row["peak_gib"],
                 "train/t_hist": wandb.Histogram(np_histogram=(counts, [k / 10 for k in range(11)]))})
    except Exception as error:  # noqa: BLE001
        say(f"warning: wandb log failed ({type(error).__name__}: {str(error)[:200]})")


def publish(api: Any, files: dict[str, Path], message: str, strict: bool = False) -> None:
    """One retried commit under the run folder of the private repo."""
    v5.commit(api, OUT_REPO, OUT_TYPE, {f"{RUN}/{k}": p for k, p in files.items()}, f"[{RUN}] {message}", strict=strict)


def save_checkpoint(env: v5.Env, cfg: Config, history: list[dict], step: int, out: Path, final: bool) -> dict[str, Path]:
    """Write the bf16 adapter and the history; returns the files to push (repo name -> local path)."""
    import torch
    from safetensors.torch import save_file

    adapter = out / "ckpt" / f"step_{step:04d}.safetensors"
    adapter.parent.mkdir(parents=True, exist_ok=True)
    save_file(v5.lora_tensors(env.lora, torch.bfloat16), str(adapter), metadata=v5.metadata(cfg, step, MANIFEST_SHA))
    history_copy = out / "train_history.json"
    v5.write(history_copy, history)
    files = {f"ckpt/{adapter.name}": adapter, "train_history.json": history_copy}
    return files | ({ADAPTER: adapter} if final else {})


def train(env: v5.Env, data: Data, cfg: Config, out: Path, api: Any, deadline: float, receipt: dict,
          run: Any) -> tuple[int, list[dict]]:
    """The loop: measure the speed, fix the step count, checkpoint every save_every steps and at the end (pushed in a
    background thread so the gpu never waits). stops early (with a final checkpoint) at `deadline`."""
    import torch

    optimizer = torch.optim.AdamW(env.lora.params(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=DEV == "cuda")
    steps = schedule(data.pairs, cfg)
    total = cfg.steps
    history: list[dict] = []
    pool = ThreadPoolExecutor(1)
    pushes: list[Future] = []
    mark = 0.0
    for step in range(1, cfg.steps + 1):
        row = train_step(env, optimizer, data, steps[step - 1], step, total, cfg)
        history.append(row)
        track(run, row)
        if step == 2:
            mark = time.monotonic()
        if step == cfg.measure_at:
            speed = (time.monotonic() - mark) / (step - 2)
            total = plan_steps(step, speed, deadline - time.time(), cfg)
            receipt |= dict(total_steps=total, measured_s_per_step=round(speed, 3),
                            seconds_to_deadline_at_measure=round(deadline - time.time()))
            v5.write(out / "config.json", receipt)
            pushes.append(pool.submit(publish, api, {"config.json": out / "config.json"}, f"config, {total} steps"))
            say(f"measured {speed:.2f} s/step: training {total} steps, eta {(total - step) * speed / 60:.1f} min, "
                f"{(deadline - time.time()) / 60:.1f} min to the training deadline")
        if step % 20 == 0 or step in (1, 5):
            recent = history[-20:]
            say(f"step {step}/{total} loss {sum(r['loss'] for r in recent) / len(recent):.4f} lr {row['lr']:.2e} "
                f"gnorm {row['grad_norm']:.4f} {sum(r['step_s'] for r in recent) / len(recent):.2f}s/step "
                f"peak {row['peak_gib']:.1f}gib")
        late = time.time() >= deadline
        if late and step < total:
            say(f"training deadline at step {step}: stopping with a final checkpoint")
        final = step >= total or late
        if final or step % cfg.save_every == 0:
            files = save_checkpoint(env, cfg, history, step, out, final)
            if final:
                for p in pushes:
                    p.result()
                publish(api, files | {"config.json": out / "config.json"}, f"step {step} (final)", strict=True)
                pool.shutdown()
                return step, history
            pushes.append(pool.submit(publish, api, files, f"step {step}"))
    raise RuntimeError("the loop ended without a final checkpoint")


# ---- run ---------------------------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    """Data + model download -> latents -> preflight -> train -> receipts."""
    import torch

    cfg = Config()
    out = Path(args.work) / "out"
    out.mkdir(parents=True, exist_ok=True)
    start = float(args.created or time.time())
    deadline = start + args.train_end_min * 60
    api = v5.hub_api()
    v5.tune_backends()
    errors: list[BaseException] = []

    def download() -> None:
        try:
            turbo = v5.fetch_models(dit=True, repo=cfg.train_repo)
            v5.dit_root(turbo, cfg.train_repo)
            v5.processor_dir()
            say("base weights downloaded")
        except BaseException as error:  # noqa: BLE001 - re-raised after join
            errors.append(error)

    weights = threading.Thread(target=download, daemon=True)
    weights.start()
    pairs, images, captions = load_dataset()
    ims = fetch(images)
    say(f"data: {len(pairs)} pairs, {len(ims)} images fetched, {(time.time() - start) / 60:.1f} min since job creation")
    weights.join()
    if errors:
        raise errors[0]
    env = v5.setup(cfg)
    say(f"model ready: {len(env.lora.names)} lora linears, {sum(p.numel() for p in env.lora.params()) / 1e6:.2f}m params")
    latents, sizes = target_latents(env, pairs, images, ims, cfg)
    data = Data(pairs, captions, ims, latents, sizes)
    say(f"{len(latents)} target latents in {len(set(sizes.values()))} buckets")
    times = t_stats(collections.Counter(sizes[p["target"]] for p in pairs), cfg)
    for bucket, row in times.items():
        say(f"t deciles {bucket}: {row}")
    reset_peak()
    try:
        check = preflight(env, data, cfg)
    except torch.cuda.OutOfMemoryError:
        say("preflight: out of memory, turning on gradient checkpointing")
        for p in env.lora.params():
            p.grad = None
        torch.cuda.empty_cache()
        reset_peak()
        cfg = dc.replace(cfg, grad_ckpt=True)
        env.net.enable_gradient_checkpointing()
        check = preflight(env, data, cfg)
    say(f"preflight {check}")
    receipt = dict(
        training=dc.asdict(cfg), base=cfg.train_repo, base_revision=v5.RAW_REV, trigger=v5.TRIGGER, adain="off",
        data=dict(manifest=f"{CACHE_REPO}/{DATA_DIR}/manifest.json", manifest_sha256=MANIFEST_SHA,
                  gates=f"{OUT_REPO}/{GATES}", composition=composition(pairs, images, cfg)),
        time_sampling="sigmoid(n(0.15, 1)) then exp shift with mu = calculate_shift(target tokens), 0.5 at 256 to 1.15 at 6400",
        t_per_bucket=times, preflight=check, lora_modules=len(env.lora.names),
        lora_params=sum(p.numel() for p in env.lora.params()),
        lora_key_layout="transformer.<module>.lora_A.weight / lora_B.weight, rank == alpha (scale 1), bf16",
        reference="512 px square, shrink 0.85-1.0 + border pad + flip; qwen3-vl and vae see the same augmented pixels",
        hub=f"{OUT_REPO}/{RUN}", gpu=torch.cuda.get_device_name(0), packages=v5.versions(),
        script_sha256=v5.digest(Path(__file__)), train_end_min_after_job_creation=args.train_end_min, argv=sys.argv)
    v5.write(out / "config.json", receipt)
    publish(api, {"config.json": out / "config.json"}, "config", strict=True)
    tracker = track_start(receipt, f"{RUN}_{MANIFEST_SHA[:10]}", out)
    if tracker is not None:
        receipt["wandb"] = tracker.url
    reset_peak()
    begin = time.monotonic()
    done, history = train(env, data, cfg, out, api, deadline, receipt, tracker)
    wall = time.monotonic() - begin
    last = history[-100:]
    summary = dict(steps=done, planned_steps=receipt.get("total_steps"), train_wall_s=round(wall, 1),
                   s_per_step=round(wall / done, 3), peak_gib=round(peak_gib(), 2),
                   final_100_loss=round(sum(r["loss"] for r in last) / len(last), 5),
                   ref_dropped_samples=sum(r["modes"].count(NOREF) for r in history),
                   empty_caption_samples=sum(r["modes"].count(EMPTY) for r in history),
                   wandb=receipt.get("wandb"), minutes_since_job_creation=round((time.time() - start) / 60, 1))
    v5.write(out / "training.json", summary)
    say(f"training done {summary}")
    publish(api, {"training.json": out / "training.json", "config.json": out / "config.json"}, "training receipt", strict=True)
    if tracker is not None:
        try:
            tracker.summary.update(summary)
            tracker.finish()
        except Exception as error:  # noqa: BLE001
            say(f"warning: wandb finish failed ({type(error).__name__})")
    say("done")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", default=f"/workspace/{RUN}")
    ap.add_argument("--created", type=float, default=float(os.environ.get("JOB_CREATED") or 0),
                    help="unix time the job was created (the nebius timeout counts from there)")
    ap.add_argument("--train-end-min", type=float, default=48.0, help="training ends this many minutes after creation")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
