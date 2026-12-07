"""Chameleon-K2 style lora v5: trained directly on krea-2-turbo (guidance 0, 8 steps) on one H200, preemption-safe.

data: 185 v4-filtered krea styles (locked-12, probe and showcase styles removed) + the 1000 k1 styles, directed
crossed (ref, target) pairs per style (different subject), at most `pairs_per_style` per style. references are
center-fit squares encoded at 384 and 512 px (24x24 / 32x32 tokens, one drawn per sample); targets keep their native
size (grid from the file, e.g. 32x48), so rotary ids are built per sample. qwen3-vl taps are encoded on the fly with
the text encoder resident (a cached joint tap is ~9 mb, ~60 gb for the schedule); the cache holds vae latents only.

stages (each reads / writes the public hf repos, so a fresh pod resumes where the last one stopped):
  manifest   cpu: build the pair manifest (+ `--pack DIR [--push]` the code bundle and showcase refs)
  cache      gpu: vae latents (ref 384 / 512, native target) in shards -> chameleon-krea2-cache/v5_turbo_cache/
  train      gpu: lora r32 / a32 on 28 dit blocks + text_fusion, resumes from krea2-style-lora/v5_turbo/ckpt
  eval       gpu: locked-12 (512 and 384 ref) + 20 showcase at 8 steps; fp32 csd / dino / clip-t vs ostris
  sref       gpu: 64-d default + fisher spaces with the v5 lora attached -> krea2-style-lora/v5_turbo/sref/

`--train-repo krea/Krea-2-Raw` (v7) trains the same lora on the undistilled raw dit instead of turbo: same architecture,
vae, text encoder and cache; the training times then follow raw's own dynamic time shift (see `calculate_shift`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import cos, exp, isfinite, pi
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, sleep, time
from typing import Any

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parent / "src", HERE.parent / "runs/krea2_textenc/upstream"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.append(str(extra))

DATA, DATA_REV, OLD_DATA_REV = ("tensorkelechi/krea2-style-refs", "989934cee637f39dfd7be5107a691be408327a71",
                                "92f770d82c446be254329bb402a151de94db5fad")
K1, K1_REV = "tensorkelechi/krea2-style-refs-k1", "87c0ccf1948bc604f535f78b9d18320c8a22b654"
CACHE_REPO, CACHE_DIR = "tensorkelechi/chameleon-krea2-cache", "v5_turbo_cache"
LORA_REPO, LORA_DIR = "tensorkelechi/krea2-style-lora", "v5_turbo"
ADAPTER_FILE = "krea2_style_lora_v5.safetensors"  # `--run-prefix` / `--adapter-name` repoint these (default = v5)
TURBO, TURBO_REV = "krea/Krea-2-Turbo", "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
RAW, RAW_REV = "krea/Krea-2-Raw", "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603"
REVISIONS = {TURBO: TURBO_REV, RAW: RAW_REV}
PROCESSOR, PROCESSOR_REV = "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"
TRIGGER = "Krea Style Reference, Use <Picture 1> as the exact style reference.\n"
TAPS = tuple(range(2, 36, 3))
VL_PIXELS = 384**2
SHARD = 256
BLOCK_LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.to_gate", "ff.gate", "ff.up", "ff.down")
FULL, EMPTY, NOREF = 0, 1, 2
CSD_MIN = 0.35
SHOW_STYLES = {
    "u10_user_sref_grid": "u10_user_sref_grid__tile03.png",
    "s12_h3_monochrome_collage_magenta": "s12_h3_monochrome_collage_magenta__l04_sea_stacks_low_tide.png",
    "s02_h3_dreamy_cerulean_gouache": "s02_h3_dreamy_cerulean_gouache__l02_terraced_rice_paddies.png",
    "s143_flour_sack_cinema_poster": "s143_flour_sack_cinema_poster__o08_espresso_moka_breakfast.png",
}
SCENES = {
    "astronaut_bench": (7001, "A solitary astronaut sitting on a wooden park bench feeding pigeons at dusk, helmet tucked under one arm."),
    "midnight_ramen": (7002, "A bustling midnight ramen stall tucked under an elevated train overpass with rising steam and glowing hanging lanterns."),
    "panther_sportscar": (7003, "A sleek black panther perched on the hood of a vintage 1970s sports car parked beside a coastal cliff overlooking the sea."),
    "jazz_bridge": (7004, "A jazz saxophonist playing alone on a rain-slicked cobblestone bridge beneath glowing streetlamps at night."),
    "botanist_desk": (7005, "A cluttered botanist's greenhouse desk overflowing with glass terrariums, brass calipers, leather notebooks, and exotic orchids."),
}
# applied to the target caption of the krea pairs, per style family (the v4 filter, scripts/krea2_v4_manifest.py)
LEAKS = {
    "u10_user_sref_grid": r"circular (?:background|object|backdrop|shape)",
    "u11_user_sref_grid": r"circular (?:sun|shape|object)|vertical rectangular shape|triangular shapes",
    "s06_charcoal_gold_leaf_wash": r"abstract geometric shapes and stains|rectangular shapes placed behind",
    "s32_h3_thick_ink_pop_cartoon": r"large circular shape",
    "s84_ndebele_geometric_mural": r"geometric (?:border|patterns)",
    "s159_seed_bead_mosaic": r"patterned background featuring circular|patterned wall with geometric",
    "s217_green_oscilloscope_vector": r"grid overlay",
    "s07_art_nouveau_lithograph": r"ornate border",
    "s86_cobalt_tin_glaze": r"(?:corner motifs|corner designs) frame|rectangular tile shows",
    "s095_daguerreotype_mirror": r"inside a frame|decorative border within a box",
    "s133_ethiopian_icon": r"within a square frame",
    "s144_rinpa_gold_screen": r"decorative border",
    "s45_leaded_cathedral_stained_glass": r"under an arched frame",
}
# ostris style-reference lora on native turbo, same cases and seeds (runs/krea2_v4_on_turbo/summary.json, a100 re-render)
OSTRIS = dict(locked12=dict(csd=0.6048, dino_leakage=0.0937, clip_t=0.2295),
              showcase=dict(csd=0.4977, dino_leakage=0.0739, clip_t=0.2944))
V4_TURBO = dict(locked12=dict(csd=0.5297, dino_leakage=0.2387, clip_t=0.2370))
CODE_NORM = 4536.0  # median injected block norm of the shipped default space at sw 1 (runs/krea2_k1_space/fit_stats.json)
VARIANT_STRENGTH, VARIANT_SIZE = 7.5465, 579.3260169664109  # shipped variant space, so a picture injects the same norm
FISHER_R, FISHER_REG, CAP_IMAGES, HELD_K1 = 300, 0.03, 4, 100
Row = dict[str, Any]


@dataclass(frozen=True)
class Config:
    """Training and evaluation settings, written next to the outputs."""

    seed: int = 12051205
    steps: int = 1600
    eff_batch: int = 8
    lr: float = 1e-4
    lr_final: float = 1e-5
    warmup: int = 40
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    rank: int = 32
    alpha: int = 32
    empty_caption_dropout: float = 0.05
    ref_dropout: float = 0.05
    ref_sizes: tuple[int, ...] = (384, 512)
    pairs_per_style: int = 6
    t_shift_mu: float = 1.15  # turbo's fixed inference time shift, applied to the sampled training times
    train_repo: str = TURBO  # frozen dit the lora is trained on (turbo, or the undistilled raw)
    dynamic_shift: bool = False  # raw's per-resolution shift (calculate_shift of the target tokens) instead of t_shift_mu
    save_every: int = 250
    inference_steps: int = 8
    resolution: int = 768
    grad_ckpt: bool = False
    compile: bool = False
    adain_weight: float = 0.0  # latent adain loss weight (0 = off, v5 behaviour)
    adain_t_max: float = 0.6  # adain only on samples whose (shifted) time is below this


# ---- small helpers -----------------------------------------------------------------------------------------------


START = time()


def say(message: str) -> None:
    """Flush a timestamped progress line."""
    print(f"[{time() - START:7.1f}s] {message}", flush=True)


def write(path: Path, value: Any) -> None:
    """Atomically write a json receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def digest(path: Path) -> str:
    """Sha256 of a file."""
    return sha256(path.read_bytes()).hexdigest()


def snap16(n: int) -> int:
    """Nearest multiple of 16 (the vae stride 8 times the patch size 2), at least 16."""
    return max(16, round(n / 16) * 16)


def grid_of(height: int, width: int) -> tuple[int, int]:
    """Packed token grid (rows, cols) of an image of this native pixel size."""
    return snap16(height) // 16, snap16(width) // 16


def lines(path: Path) -> list[Row]:
    """Read a jsonl file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---- manifest ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Img:
    """One source image: where it lives, its style, subject and the caption used when it is the target."""

    id: str
    style: str
    subject: str
    caption: str
    repo: str
    rev: str
    file: str


@dataclass(frozen=True)
class Pair:
    """A directed (reference, target) pair of one style with different subjects."""

    style: str
    ref: str
    target: str


@dataclass(frozen=True)
class Manifest:
    """The training pairs, the images they use and the styles held out of training."""

    pairs: tuple[Pair, ...]
    images: dict[str, Img]
    excluded: tuple[str, ...]

    def sha(self) -> str:
        """Fingerprint of the pair list (the cache and every checkpoint are tied to it)."""
        return sha256("\n".join(f"{p.style} {p.ref} {p.target}" for p in self.pairs).encode()).hexdigest()


def v3_img(row: Row) -> Img:
    """A krea-2 v3 dataset row (images_v3/ lives in the newer snapshot, images/ in the older one)."""
    new = row["file_name"].startswith("images_v3/")
    return Img(row["image_id"], row["style_id"], row["subject_id"], row["caption_qwen3vl"], DATA,
               DATA_REV if new else OLD_DATA_REV, row["file_name"])


def k1_img(row: Row) -> Img:
    """A k1 dataset row; its style-neutral subject prompt is the caption."""
    return Img(row["image_id"], row["style_id"], row["subject_id"], row["subject_prompt"], K1, K1_REV, row["file_name"])


def v4_filter(pairs: Sequence[Row], meta: dict[str, Row]) -> list[Row]:
    """The v4 filter: both csd_within_mean >= .35 and no style-framing phrase in the target caption."""
    kept = []
    for p in pairs:
        low = min(meta[p[f"{r}_image_id"]]["csd_within_mean"] for r in ("ref", "target"))
        pattern = LEAKS.get(p["style_id"])
        if low >= CSD_MIN and not (pattern and re.search(pattern, meta[p["target_image_id"]]["caption_qwen3vl"], re.I)):
            kept.append(p)
    return kept


def balance(candidates: Sequence[Pair], cap: int, rng: Random) -> list[Pair]:
    """Up to `cap` pairs of one style, greedily spreading target use, then reference use, evenly."""
    pool = list(candidates)
    rng.shuffle(pool)
    picked: list[Pair] = []
    targets: Counter[str] = Counter()
    refs: Counter[str] = Counter()
    while pool and len(picked) < cap:
        best = min(range(len(pool)), key=lambda i: (targets[pool[i].target], refs[pool[i].ref], i))
        pair = pool.pop(best)
        picked.append(pair)
        targets[pair.target] += 1
        refs[pair.ref] += 1
    return picked


def held_out_styles(eval_pairs: Sequence[Row]) -> list[str]:
    """Every style the evaluation touches: the 18 eval-split styles (locked-12, probes) and the 4 showcase styles."""
    return sorted({p["style_id"] for p in eval_pairs} | set(SHOW_STYLES))


def build_manifest(v3_pairs: Sequence[Row], v3_meta: dict[str, Row], eval_pairs: Sequence[Row], k1_rows: Sequence[Row],
                   per_style: int, seed: int) -> Manifest:
    """v4-filtered krea pairs plus crossed k1 pairs, held-out styles removed, capped and balanced per style."""
    excluded = set(held_out_styles(eval_pairs))
    images: dict[str, Img] = {}
    candidates: dict[str, list[Pair]] = defaultdict(list)
    for p in v4_filter(v3_pairs, v3_meta):
        if p["style_id"] in excluded:
            continue
        ref, target = (v3_img(v3_meta[p[f"{r}_image_id"]]) for r in ("ref", "target"))
        if ref.subject != target.subject:
            images |= {ref.id: ref, target.id: target}
            candidates[ref.style].append(Pair(ref.style, ref.id, target.id))
    by_style: dict[str, list[Img]] = defaultdict(list)
    for row in k1_rows:
        if row["style_id"] not in excluded:
            by_style[row["style_id"]].append(k1_img(row))
    for style, group in by_style.items():
        if len({i.subject for i in group}) != len(group):
            raise ValueError(f"duplicate subject inside k1 style {style}")
        for ref in group:
            for target in group:
                if ref.subject != target.subject:
                    images |= {ref.id: ref, target.id: target}
                    candidates[style].append(Pair(style, ref.id, target.id))
    pairs = []
    for style in sorted(candidates):
        pairs += sorted(balance(candidates[style], per_style, Random(f"{seed}:{style}")), key=lambda p: (p.ref, p.target))
    used = {i for p in pairs for i in (p.ref, p.target)}
    return Manifest(tuple(pairs), {i: images[i] for i in sorted(used)}, tuple(sorted(excluded)))


def check_manifest(m: Manifest, eval_pairs: Sequence[Row], per_style: int) -> None:
    """Hard checks: no held-out style or image in training, different subjects, per-style cap, same style in a pair."""
    held = set(held_out_styles(eval_pairs))
    held_images = {p[f"{r}_image_id"] for p in eval_pairs for r in ("ref", "target")}
    styles = {p.style for p in m.pairs}
    if styles & held or {i.style for i in m.images.values()} & held or set(m.images) & held_images:
        raise ValueError("a held-out style or image is in the training manifest")
    if any(m.images[p.ref].subject == m.images[p.target].subject or m.images[p.ref].style != m.images[p.target].style
           or p.ref == p.target for p in m.pairs):
        raise ValueError("a pair has the same subject or crosses styles")
    if max(Counter(p.style for p in m.pairs).values()) > per_style:
        raise ValueError("a style exceeds the per-style cap")


def summarize(m: Manifest) -> Row:
    """Counts printed by `manifest`."""
    per = Counter(p.style for p in m.pairs)
    k1 = {s for s in per if s.startswith("k1_")}
    return dict(styles=len(per), krea_styles=len(per) - len(k1), k1_styles=len(k1), pairs=len(m.pairs),
                krea_pairs=sum(c for s, c in per.items() if s not in k1), k1_pairs=sum(per[s] for s in k1),
                images=len(m.images), pairs_per_style_min=min(per.values()), pairs_per_style_max=max(per.values()),
                pairs_per_style_mean=round(mean(per.values()), 3), excluded_styles=len(m.excluded), sha256=m.sha())


@dataclass(frozen=True)
class Case:
    """One evaluation render: seed, caption and where its reference image lives."""

    name: str
    group: str
    style: str
    seed: int
    caption: str
    repo: str
    rev: str | None
    file: str


def build_cases(eval_pairs: Sequence[Row], v3_meta: dict[str, Row]) -> list[Case]:
    """The 12 locked styles (dataset eval refs, seeds and captions of v4) and the 4 styles x 5 scenes showcase."""
    out = []
    for p in eval_pairs:
        if p["eval_group"] == "v1_locked_12":
            ref, target = (v3_img(v3_meta[p[f"{r}_image_id"]]) for r in ("ref", "target"))
            out.append(Case(p["style_id"], "locked12", p["style_id"], p["seed"], target.caption, ref.repo, ref.rev, ref.file))
    for style, file in SHOW_STYLES.items():
        for scene, (seed, prompt) in SCENES.items():
            out.append(Case(f"{style}__{scene}", "showcase", style, seed, prompt, CACHE_REPO, None,
                            f"{CACHE_DIR}/bundle/inputs/showcase_refs/{file}"))
    if sum(c.group == "locked12" for c in out) != 12 or sum(c.group == "showcase" for c in out) != 20:
        raise ValueError("unexpected evaluation case matrix")
    return out


def hub_file(repo: str, name: str, rev: str | None = None) -> Path:
    """Local path of one file of a public dataset repo (hub cache)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, revision=rev, repo_type="dataset"))


def load_inputs(per_style: int, seed: int) -> tuple[Manifest, list[Case], list[Row]]:
    """Fetch the public metadata and build the manifest, the evaluation cases and the held-out eval pairs."""
    v3_pairs = lines(hub_file(DATA, "pairs_train_v3.jsonl", DATA_REV))
    eval_pairs = lines(hub_file(DATA, "pairs_eval_v3.jsonl", DATA_REV))
    v3_meta = {r["image_id"]: r for r in lines(hub_file(DATA, "metadata_v3.jsonl", DATA_REV))}
    k1_rows = lines(hub_file(K1, "metadata.jsonl", K1_REV))
    m = build_manifest(v3_pairs, v3_meta, eval_pairs, k1_rows, per_style, seed)
    check_manifest(m, eval_pairs, per_style)
    return m, build_cases(eval_pairs, v3_meta), eval_pairs


def manifest_stage(args: argparse.Namespace) -> None:
    """Build, check and write the manifest; optionally pack the code bundle for the pod."""
    cfg = Config(pairs_per_style=args.pairs_per_style)
    m, cases, _ = load_inputs(cfg.pairs_per_style, cfg.seed)
    report = summarize(m)
    write(args.work / "manifest.json", dict(summary=report, excluded_styles=list(m.excluded),
                                            pairs=[asdict(p) for p in m.pairs], images=[asdict(i) for i in m.images.values()],
                                            cases=[asdict(c) for c in cases]))
    say(f"manifest {json.dumps(report)}")
    say(f"cases {Counter(c.group for c in cases)}")
    if args.pack:
        pack(args.pack, args.push)


def pack(folder: Path, push: bool) -> None:
    """Copy the untracked code and the showcase refs to a bundle folder; upload it only with --push."""
    from shutil import copyfile

    root = HERE.parent
    files = {"krea2_turbo_lora_v5.py": HERE / "krea2_turbo_lora_v5.py",
             "ostris_krea2_edit_pipeline.py": root / "runs/krea2_textenc/upstream/ostris_krea2_edit_pipeline.py",
             "chameleon/judges.py": root / "src/chameleon/judges.py",
             "chameleon/krea2_sref.py": root / "src/chameleon/krea2_sref.py",
             **{f"inputs/showcase_refs/{f}": root / "runs/krea2_v3_showcase/refs" / f for f in SHOW_STYLES.values()}}
    for name, source in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, folder / name)
    say(f"packed {len(files)} files into {folder}")
    if push:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=str(folder), path_in_repo=f"{CACHE_DIR}/bundle", repo_id=CACHE_REPO,
                              repo_type="dataset", commit_message="[v5] code bundle and showcase refs")
        say("pushed bundle")


# ---- schedule and learning rate ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """One training sample: pair, dropout mode and the reference resolution drawn for it."""

    pair: Pair
    mode: int
    ref_size: int


def schedule(pairs: Sequence[Pair], cfg: Config) -> list[Sample]:
    """Shuffled epochs of pairs with exact 5% empty-caption and 5% no-ref draws and balanced ref sizes."""
    rng = Random(cfg.seed)
    total = cfg.steps * cfg.eff_batch
    order: list[Pair] = []
    while len(order) < total:
        epoch = list(pairs)
        rng.shuffle(epoch)
        order.extend(epoch)
    empty, noref = round(total * cfg.empty_caption_dropout), round(total * cfg.ref_dropout)
    modes = [EMPTY] * empty + [NOREF] * noref + [FULL] * (total - empty - noref)
    sizes = [cfg.ref_sizes[i % len(cfg.ref_sizes)] for i in range(total)]
    rng.shuffle(modes)
    rng.shuffle(sizes)
    return [Sample(p, m, s) for p, m, s in zip(order[:total], modes, sizes, strict=True)]


def lr_at(step: int, cfg: Config) -> float:
    """Linear warmup over `warmup` steps, then cosine from lr to lr_final at the last step."""
    if step <= cfg.warmup:
        return cfg.lr * step / cfg.warmup
    progress = (step - cfg.warmup) / (cfg.steps - cfg.warmup)
    return cfg.lr_final + (cfg.lr - cfg.lr_final) * (1 + cos(pi * progress)) / 2


def calculate_shift(tokens: int, base_len: int = 256, max_len: int = 6400, base: float = 0.5, top: float = 1.15) -> float:
    """Raw's time-shift mu: linear in the image token count (same formula as the vendored pipeline's calculate_shift)."""
    slope = (top - base) / (max_len - base_len)
    return tokens * slope + base - slope * base_len


def train_mu(cfg: Config, grid: tuple[int, int]) -> float:
    """Shift of one training sample: raw's dynamic value for its target grid, or turbo's fixed one."""
    return calculate_shift(grid[0] * grid[1]) if cfg.dynamic_shift else cfg.t_shift_mu


def shift_time(t: float, mu: float) -> float:
    """Turbo's exponential time shift e^mu t / (e^mu t + 1 - t)."""
    return exp(mu) * t / (exp(mu) * t + 1 - t)


# ---- lora (fp32 masters, forward hooks on the frozen dit, ostris / diffusers key layout) -------------------------


def target_names(net: Any) -> list[str]:
    """28 x 8 dit block linears plus 4 x 8 text-fusion block linears (the 256 linears of the ostris adapter)."""
    names = [f"transformer_blocks.{i}.{n}" for i in range(len(net.transformer_blocks)) for n in BLOCK_LINEARS]
    names += [f"text_fusion.{group}.{i}.{n}" for group in ("layerwise_blocks", "refiner_blocks")
              for i in range(len(getattr(net.text_fusion, group))) for n in BLOCK_LINEARS]
    return names


@dataclass(frozen=True)
class LoRA:
    """Module names, fp32 (down, up) masters and the on / off switch of the hooks."""

    names: tuple[str, ...]
    weights: tuple[tuple[Any, Any], ...]
    state: Row  # {"on": bool}

    def params(self) -> list[Any]:
        """All trainable matrices."""
        return [p for pair in self.weights for p in pair]


def init_weights(net: Any, rank: int, seed: int, device: str) -> tuple[tuple[Any, Any], ...]:
    """Kaiming-uniform down and zero up matrices from the pinned seed."""
    import torch
    from torch import nn

    rng = torch.Generator(device=device).manual_seed(seed)
    pairs = []
    for name in target_names(net):
        linear = net.get_submodule(name)
        down = torch.empty(rank, linear.in_features, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(down, a=5**0.5, generator=rng)
        up = torch.zeros(linear.out_features, rank, device=device, dtype=torch.float32)
        pairs.append((nn.Parameter(down), nn.Parameter(up)))
    return tuple(pairs)


def lora_delta(x: Any, down: Any, up: Any, scale: float) -> Any:
    """The residual of one hooked linear: scale * (x @ down.T) @ up.T, computed in x's dtype."""
    from torch.nn import functional as F

    return F.linear(F.linear(x, down.to(x.dtype)), up.to(x.dtype)) * scale


def attach(net: Any, cfg: Config, device: str = "cuda", expect: int | None = 256) -> LoRA:
    """Hook the lora residual onto each target linear; the native dit forward stays untouched."""
    names = tuple(target_names(net))
    if len(set(names)) != len(names) or (expect is not None and len(names) != expect):
        raise ValueError(f"expected {expect} lora modules, found {len(names)}")
    lora = LoRA(names, init_weights(net, cfg.rank, cfg.seed, device), {"on": True})
    scale = cfg.alpha / cfg.rank

    def hook(down: Any, up: Any) -> Callable:
        """Residual for one linear."""
        def apply(_module: Any, args: tuple, output: Any) -> Any:
            return output + lora_delta(args[0], down, up, scale) if lora.state["on"] else None
        return apply

    for name, (down, up) in zip(names, lora.weights, strict=True):
        net.get_submodule(name).register_forward_hook(hook(down, up))
    return lora


def lora_tensors(lora: LoRA, dtype: Any) -> dict[str, Any]:
    """Diffusers / ostris keys: transformer.<module>.lora_A.weight (down) and .lora_B.weight (up)."""
    return {f"transformer.{name}.lora_{side}.weight": p.detach().to(dtype).cpu().contiguous()
            for name, pair in zip(lora.names, lora.weights, strict=True) for side, p in zip("AB", pair, strict=True)}


def metadata(cfg: Config, step: int, m_sha: str) -> dict[str, str]:
    """Safetensors header of an exported adapter."""
    raw = cfg.train_repo == RAW
    return dict(format="pt", base_model=cfg.train_repo, base_revision=REVISIONS[cfg.train_repo], rank=str(cfg.rank), alpha=str(cfg.alpha),
                reference_attention="two-way joint, ref tokens at t=0", reference_resolutions=",".join(map(str, cfg.ref_sizes)),
                optimizer_step=str(step), manifest_sha256=m_sha, vision_taps=",".join(map(str, TAPS)),
                trigger=TRIGGER.rstrip(), dtype="bf16", guidance="none (cfg 3.5 at inference)" if raw else "0",
                inference_steps="28" if raw else str(cfg.inference_steps), time_shift="dynamic" if cfg.dynamic_shift else str(cfg.t_shift_mu))


# ---- hub i/o -----------------------------------------------------------------------------------------------------


def hub_api() -> Any:
    """Authenticated hub client (HF_TOKEN from the environment)."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not api.token:
        raise SystemExit("HF_TOKEN is not set (the stages push to the hub)")
    return api


def commit(api: Any, repo: str, repo_type: str, files: dict[str, Path], message: str, strict: bool = True) -> None:
    """One atomic commit of local files at repo paths, retried; with strict=False a final failure is only reported."""
    from huggingface_hub import CommitOperationAdd

    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in files.items()]
    for attempt in range(4):
        try:
            api.create_commit(repo_id=repo, repo_type=repo_type, operations=operations, commit_message=message)
            say(f"uploaded {len(files)} files: {message}")
            return
        except Exception as error:  # noqa: BLE001 - network flakes must not kill a run
            say(f"upload attempt {attempt + 1} failed: {str(error)[:120]}")
            if attempt == 3:
                if strict:
                    raise
            else:
                sleep(2 ** attempt)


def hub_has(api: Any, repo: str, repo_type: str, name: str) -> bool:
    """Whether a file exists on the hub right now."""
    return bool(api.file_exists(repo_id=repo, repo_type=repo_type, filename=name))


def push_folder(api: Any, folder: Path, repo: str, repo_type: str, prefix: str, message: str) -> None:
    """Upload every file of a folder under a repo prefix in one commit."""
    commit(api, repo, repo_type, {f"{prefix}/{p.relative_to(folder)}": p for p in sorted(folder.rglob("*")) if p.is_file()}, message)


def fetch_images(images: Sequence[Img]) -> dict[str, Path]:
    """Download (hub-cached, parallel) every source image; returns id -> local path."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    def one(img: Img) -> Path:
        return Path(hf_hub_download(img.repo, img.file, revision=img.rev, repo_type="dataset"))

    with ThreadPoolExecutor(16) as pool:
        paths = list(pool.map(one, images))
    return {i.id: p for i, p in zip(images, paths, strict=True)}


def fetch_models(dit: bool, repo: str = TURBO) -> Path:
    """Pinned turbo (scheduler, and its transformer when `repo` is turbo) plus the raw text encoder / tokenizer / vae it
    shares (and raw's transformer when `repo` is raw; find it with `dit_root`)."""
    from huggingface_hub import snapshot_download

    turbo = Path(snapshot_download(TURBO, revision=TURBO_REV, allow_patterns=[
        "model_index.json", "scheduler/*", *(["transformer/*"] if dit and repo == TURBO else [])]))
    raw = Path(snapshot_download(RAW, revision=RAW_REV, allow_patterns=[
        "text_encoder/*", "tokenizer/*", "vae/*", *(["transformer/*"] if dit and repo == RAW else [])]))
    for name in ("text_encoder", "tokenizer", "vae"):
        if not (turbo / name).exists():
            (turbo / name).symlink_to(raw / name, target_is_directory=True)
    return turbo


def dit_root(turbo: Path, repo: str) -> Path:
    """The pinned snapshot folder that holds `transformer/` of the training base (after `fetch_models(True, repo)`)."""
    from huggingface_hub import snapshot_download

    return turbo if repo == TURBO else Path(snapshot_download(RAW, revision=RAW_REV, allow_patterns=["transformer/*"]))


def processor_dir() -> str:
    """Pinned qwen3-vl processor files."""
    from huggingface_hub import snapshot_download

    return snapshot_download(PROCESSOR, revision=PROCESSOR_REV, allow_patterns=["*.json", "merges.txt"])


# ---- model loading and conditioning ------------------------------------------------------------------------------


def versions() -> Row:
    """Installed package versions for the config receipt."""
    from importlib.metadata import version

    return {n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "accelerate", "huggingface_hub")}


def tune_backends() -> None:
    """TF32 and cudnn autotune for the bf16 dit."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def load_pipe(turbo: Path, text: bool) -> Any:
    """The vendored pipeline without its dit: vae, scheduler and (optionally) the qwen3-vl encoder on cuda."""
    import torch
    from transformers import AutoProcessor

    from chameleon.krea2_sref import fast_patch_embed
    from ostris_krea2_edit_pipeline import Krea2OstrisEditPipeline

    kwargs = {} if text else {"text_encoder": None}
    pipe = Krea2OstrisEditPipeline.from_pretrained(str(turbo), transformer=None, torch_dtype=torch.bfloat16, **kwargs)
    if not pipe.config.is_distilled or tuple(pipe.text_encoder_select_layers) != TAPS:
        raise RuntimeError("expected the distilled turbo pipeline with the v4 text taps")
    pipe.vae.requires_grad_(False).eval().cuda()
    if text:
        pipe._vl_processor = AutoProcessor.from_pretrained(processor_dir(), local_files_only=True)
        pipe.text_encoder.requires_grad_(False).eval().cuda()
        fast_patch_embed(pipe.text_encoder)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_dit(turbo: Path) -> Any:
    """The frozen bf16 transformer under `turbo / transformer` on cuda (turbo's, or raw's through `dit_root`)."""
    import torch
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    net = Krea2Transformer2DModel.from_pretrained(str(turbo), subfolder="transformer", torch_dtype=torch.bfloat16,
                                                  device_map={"": "cuda"}).eval().requires_grad_(False)
    if (net.hidden_size, len(net.transformer_blocks)) != (6144, 28):
        raise RuntimeError("unexpected krea 2 transformer architecture")
    return net


def encode_taps(pipe: Any, prompts: list[str], images: list[Any] | None = None) -> list[Any]:
    """Batched qwen3-vl taps [len, 12, 2560] per prompt (upstream chat wrapper, separately tokenized suffix; as v4)."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    prefix, start = pipe.prompt_template_encode_prefix, pipe.prompt_template_encode_start_idx
    suffix = pipe.tokenizer([pipe.prompt_template_encode_suffix], return_tensors="pt")
    extras: Row = {}
    if images is None:
        tokens = pipe.tokenizer([prefix + p for p in prompts], truncation=True, max_length=512 + start, padding=True,
                                return_tensors="pt")
    else:
        placeholder = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
        tokens = pipe.vl_processor(text=[prefix + placeholder + p for p in prompts], images=images, padding=True,
                                   return_tensors="pt", do_rescale=False)
        extras = {k: v for k, v in tokens.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
    keep = tokens.attention_mask.bool()
    suffix_ids = suffix.input_ids[0]
    rows = [torch.cat((ids[valid], suffix_ids)) for ids, valid in zip(tokens.input_ids, keep, strict=True)]
    lengths = [len(r) for r in rows]
    ids = pad_sequence(rows, batch_first=True, padding_value=pipe.tokenizer.pad_token_id).cuda()
    valid = torch.arange(ids.shape[1], device="cuda")[None] < torch.tensor(lengths, device="cuda")[:, None]
    extras = {k: v.to("cuda", torch.bfloat16) if v.is_floating_point() else v.cuda() for k, v in extras.items()}
    if "mm_token_type_ids" in tokens:
        types = [torch.cat((r[m], torch.zeros_like(suffix_ids, dtype=r.dtype)))
                 for r, m in zip(tokens.mm_token_type_ids, keep, strict=True)]
        extras["mm_token_type_ids"] = pad_sequence(types, batch_first=True).cuda()
    output = pipe.text_encoder(input_ids=ids, attention_mask=valid, output_hidden_states=True, use_cache=False, **extras)
    tapped = torch.stack([output.hidden_states[i][:, start:] for i in TAPS], dim=2)
    return [row[: n - start].clone() for row, n in zip(tapped, lengths, strict=True)]


def rgb(path: Path | str) -> Any:
    """Read an rgb image."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def vl_view(pipe: Any, image: Any) -> Any:
    """The coarse 384^2-area qwen3-vl view of a reference (never upscaled), on cuda."""
    return pipe._prep_vl_images([pipe._to_chw_tensor(image).cuda()], VL_PIXELS)[0]


def ref_geometry(pipe: Any, size: int) -> tuple[int, Any]:
    """Token count and rotary ids of one center-fit reference of `size` px, from the pipeline's own packing."""
    import torch

    zeros = torch.zeros(16, size // 8, size // 8, device="cuda")
    tokens, ids = pipe._pack_reference_latents([zeros], torch.device("cuda"), torch.bfloat16)
    if tokens.shape != (1, (size // 16) ** 2, 64) or not (ids[:, 0] == 1).all():
        raise RuntimeError("unexpected reference packing")
    return tokens.shape[1], ids


# ---- cache -------------------------------------------------------------------------------------------------------


def shard_name(k: int) -> str:
    """Repo path of one cache shard."""
    return f"{CACHE_DIR}/shards/shard_{k:04d}.pt"


def encode_latents(pipe: Any, images: list[Any]) -> list[Any]:
    """Packed normalised vae posterior modes [tokens, 64] (bf16, cpu) of equally sized images, batched by size."""
    import torch

    mu = torch.tensor(pipe.vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std, device="cuda").view_as(mu)
    out: list[Any] = [None] * len(images)
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, im in enumerate(images):
        groups[im.size].append(i)
    for (w, h), idx in groups.items():
        bs = 32 if max(w, h) <= 512 else 16
        for first in range(0, len(idx), bs):
            chunk = idx[first:first + bs]
            pixels = pipe.image_processor.preprocess([images[i] for i in chunk], height=h, width=w).to("cuda", torch.bfloat16)
            mode = pipe.vae.encode(pixels.unsqueeze(2)).latent_dist.mode()
            packed = pipe._pack_latents(((mode.float() - mu) / std).to(torch.bfloat16)[:, :, 0]).cpu()
            if packed.shape[1:] != ((h // 16) * (w // 16), 64) or not packed.isfinite().all():
                raise ValueError("unexpected vae latents")
            for i, tokens in zip(chunk, packed, strict=True):
                out[i] = tokens.clone()
    return out


def encode_shard(pipe: Any, ids: list[str], m: Manifest, paths: dict[str, Path]) -> Row:
    """Latents of one shard: refs at 384 and 512 (center-fit squares) and the native-size target."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image, ImageOps

    with ThreadPoolExecutor(8) as pool:
        sources = list(pool.map(lambda i: rgb(paths[i]), ids))
        out: Row = dict(ids=ids, hw=[(s.height, s.width) for s in sources])
        for size in (384, 512):
            fitted = list(pool.map(lambda s: ImageOps.fit(s, (size, size), Image.Resampling.LANCZOS), sources))
            out[f"r{size}"] = encode_latents(pipe, fitted)
        native = list(pool.map(lambda s: ImageOps.fit(s, (snap16(s.width), snap16(s.height)), Image.Resampling.LANCZOS), sources))
    out["tgt"] = encode_latents(pipe, native)
    return out


def cache_stage(args: argparse.Namespace) -> None:
    """Encode the missing latent shards (each uploaded as soon as it is written) and check the batched taps."""
    import torch

    cfg = Config(pairs_per_style=args.pairs_per_style)
    m, _, _ = load_inputs(cfg.pairs_per_style, cfg.seed)
    api = hub_api()
    ids = sorted(m.images)
    shards = [ids[i:i + SHARD] for i in range(0, len(ids), SHARD)]
    remote = set(api.list_repo_files(CACHE_REPO, repo_type="dataset"))
    manifest_json = args.work / "cache/manifest.json"
    write(manifest_json, dict(sha256=m.sha(), shard=SHARD, shards=len(shards), images=len(ids)))
    done = f"{CACHE_DIR}/cache.json" in remote and all(shard_name(k) in remote for k in range(len(shards)))
    if done and json.loads(hub_file(CACHE_REPO, f"{CACHE_DIR}/manifest.json").read_text())["sha256"] == m.sha():
        say(f"cache complete on the hub ({len(shards)} shards)")
        return
    todo = [k for k in range(len(shards)) if shard_name(k) not in remote]
    say(f"cache: {len(todo)} of {len(shards)} shards to encode")
    tune_backends()
    turbo = fetch_models(dit=False)
    paths = fetch_images(list(m.images.values()))
    pipe = load_pipe(turbo, text=True)
    begin = monotonic()
    with torch.inference_mode():
        for n, k in enumerate(todo, 1):
            local = args.work / "cache" / Path(shard_name(k)).name
            torch.save(encode_shard(pipe, shards[k], m, paths), local)
            commit(api, CACHE_REPO, "dataset", {shard_name(k): local}, f"[v5] cache shard {k}")
            say(f"cache shard {k} done ({n}/{len(todo)}, {(monotonic() - begin) / n:.1f} s/shard)")
        similarity = check_taps(pipe, m, paths)
    report = dict(images=len(ids), shards=len(shards), batched_vs_native_cosine=similarity, manifest_sha256=m.sha(),
                  wall_s=monotonic() - begin, packages=versions())
    write(args.work / "cache/cache.json", report)
    commit(api, CACHE_REPO, "dataset", {f"{CACHE_DIR}/manifest.json": manifest_json,
                                        f"{CACHE_DIR}/cache.json": args.work / "cache/cache.json"}, "[v5] cache complete")


def check_taps(pipe: Any, m: Manifest, paths: dict[str, Path]) -> float:
    """Batched joint taps of a few real pairs must match the pipeline's native single-prompt encoder."""
    import torch
    from torch.nn import functional as F

    pairs = m.pairs[:: max(1, len(m.pairs) // 4)][:4]
    prompts = [TRIGGER + m.images[p.target].caption for p in pairs]
    views = [vl_view(pipe, rgb(paths[p.ref])) for p in pairs]
    batched = encode_taps(pipe, prompts, views)
    worst = 1.0
    for text, view, row in zip(prompts, views, batched, strict=True):
        native = pipe._encode_single_prompt(text, [view], device=torch.device("cuda")).float()
        if native.shape != row.shape:
            raise ValueError(f"batched taps shape {tuple(row.shape)} differs from native {tuple(native.shape)}")
        worst = min(worst, F.cosine_similarity(native.flatten(), row.float().flatten(), dim=0).item())
    if worst < 0.999:
        raise ValueError(f"batched taps differ from native: cosine {worst:.6f}")
    say(f"batched taps match native, worst cosine {worst:.6f}")
    return worst


def load_cache(m: Manifest, work: Path) -> Row:
    """All shards in ram: id -> dict(r384, r512, tgt, hw)."""
    import torch
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(CACHE_REPO, repo_type="dataset", allow_patterns=[f"{CACHE_DIR}/shards/*", f"{CACHE_DIR}/manifest.json"]))
    if json.loads((root / CACHE_DIR / "manifest.json").read_text())["sha256"] != m.sha():
        raise RuntimeError("the hub cache was built from a different manifest; rerun the cache stage")
    out: Row = {}
    for shard in sorted((root / CACHE_DIR / "shards").glob("shard_*.pt")):
        s = torch.load(shard, map_location="cpu", weights_only=True)
        for j, i in enumerate(s["ids"]):
            out[i] = dict(r384=s["r384"][j], r512=s["r512"][j], tgt=s["tgt"][j], hw=s["hw"][j])
    if set(m.images) - set(out):
        raise RuntimeError(f"cache misses {len(set(m.images) - set(out))} images")
    return out


# ---- training ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Env:
    """Loaded model state shared by training and evaluation."""

    pipe: Any
    net: Any
    call: Callable
    lora: LoRA
    ref_ids: dict[int, Any]  # ref size -> (tokens, 3) rotary ids, ostris placement (frame axis 1)


def forward(env: Env, x: Any, t: Any, taps: Any, ref: Any | None, size: int, grid: tuple[int, int]) -> Any:
    """One native forward on [text, noisy target, clean ref]; returns the target velocity."""
    import torch

    ids = env.pipe.prepare_position_ids(taps.shape[1], grid[0], grid[1], x.device)
    hidden, ref_len = x, 0
    if ref is not None:
        hidden, ids, ref_len = torch.cat((x, ref), dim=1), torch.cat((ids, env.ref_ids[size]), dim=0), ref.shape[1]
    out = env.call(hidden_states=hidden, encoder_hidden_states=taps, timestep=t, position_ids=ids,
                   encoder_attention_mask=None, ref_seq_len=ref_len, return_dict=False)[0]
    if out.shape != x.shape:
        raise RuntimeError(f"unexpected velocity shape {tuple(out.shape)}")
    return out


def sample_taps(env: Env, batch: Sequence[Sample], m: Manifest, paths: dict[str, Path],
                vl_cache: dict[str, Any] | None = None) -> list[Any]:
    """Qwen3-VL taps of each sample under its dropout mode; image prompts and plain prompts are batched separately."""
    import torch

    jobs: dict[bool, list[tuple[int, str, Any]]] = {True: [], False: []}
    for i, s in enumerate(batch):
        caption = m.images[s.pair.target].caption
        text = {FULL: TRIGGER + caption, EMPTY: TRIGGER, NOREF: caption}[s.mode]
        jobs[s.mode != NOREF].append((i, text, s.pair.ref))
    out: list[Any] = [None] * len(batch)
    with torch.no_grad():
        for with_image, group in jobs.items():
            if group:
                if with_image:
                    views = []
                    for _, _, ref in group:
                        if vl_cache is not None and ref in vl_cache:
                            views.append(vl_cache[ref].cuda(non_blocking=True))
                        else:
                            v = vl_view(env.pipe, rgb(paths[ref]))
                            if vl_cache is not None:
                                vl_cache[ref] = v.cpu()
                            views.append(v)
                else:
                    views = None
                for (i, _, _), row in zip(group, encode_taps(env.pipe, [t for _, t, _ in group], views), strict=True):
                    if row.shape[1:] != (12, 2560) or not row.isfinite().all():
                        raise ValueError("invalid text features")
                    out[i] = row[None]
    return out


def train_step(env: Env, optimizer: Any, batch: Sequence[Sample], taps: list[Any], cache: Row, m: Manifest, step: int,
               cfg: Config, sync: bool = False) -> Row:
    """One optimizer step of eff_batch single-sample forward / backward passes at native target size."""
    import torch
    from torch.nn import functional as F

    begin = monotonic()
    lr = lr_at(step, cfg)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    rng = torch.Generator(device="cuda").manual_seed(cfg.seed + step)
    losses, fms, adains = [], [], []
    for s, text in zip(batch, taps, strict=True):
        entry = cache[s.pair.target]
        clean = entry["tgt"][None].cuda(non_blocking=True)
        ref = None if s.mode == NOREF else cache[s.pair.ref][f"r{s.ref_size}"][None].cuda(non_blocking=True)
        t = shift_time(torch.randn(1, device="cuda", generator=rng).sigmoid(), train_mu(cfg, grid_of(*entry["hw"])))
        noise = torch.randn(clean.shape, device="cuda", generator=rng)
        x = torch.lerp(clean.float(), noise, t[:, None, None]).to(torch.bfloat16)
        pred = forward(env, x, t.to(torch.bfloat16), text, ref, s.ref_size, grid_of(*entry["hw"]))
        fm = F.mse_loss(pred.float(), noise - clean.float())
        loss, adain = fm, None
        if ref is not None and cfg.adain_weight > 0 and float(t.item()) < cfg.adain_t_max:
            x0_hat = x.float() - t[:, None, None].float() * pred.float()
            ref_f = ref.float()
            adain = F.mse_loss(x0_hat.mean(1), ref_f.mean(1)) + F.mse_loss(x0_hat.std(1).clamp_min(1e-4),
                                                                           ref_f.std(1).clamp_min(1e-4))
            loss = fm + cfg.adain_weight * adain
        (loss / len(batch)).backward()
        losses.append(loss.item())
        fms.append(fm.item())
        if adain is not None:
            adains.append(adain.item())
    total = torch.nn.utils.clip_grad_norm_(env.lora.params(), cfg.grad_clip).item()
    loss_value = mean(losses)
    if not isfinite(loss_value) or not isfinite(total):
        raise RuntimeError(f"invalid loss or gradient at step {step}: {loss_value} {total}")
    optimizer.step()
    if sync:
        torch.cuda.synchronize()
    return dict(step=step, loss=loss_value, fm=mean(fms), adain=mean(adains) if adains else None, adain_n=len(adains),
                lr=lr, grad_norm=total, step_s=monotonic() - begin,
                modes=[s.mode for s in batch], ref_sizes=[s.ref_size for s in batch],
                peak_gib=torch.cuda.max_memory_reserved() / 2**30)


def setup(cfg: Config) -> Env:
    """Pinned turbo pipeline with the text encoder resident, the frozen training dit (turbo or raw) and the hooked lora."""
    import torch

    turbo = fetch_models(dit=True, repo=cfg.train_repo)
    pipe = load_pipe(turbo, text=True)
    net = load_dit(dit_root(turbo, cfg.train_repo))
    pipe.transformer = net
    if cfg.grad_ckpt:
        net.enable_gradient_checkpointing()
    lora = attach(net, cfg)
    call = torch.compile(net) if cfg.compile else net
    return Env(pipe, net, call, lora, {s: ref_geometry(pipe, s)[1] for s in cfg.ref_sizes})


def save_checkpoint(api: Any, env: Env, optimizer: Any, cfg: Config, m: Manifest, step: int, history: list[Row],
                    out: Path, final: bool) -> None:
    """Write the bf16 adapter and the resumable fp32 state locally and push them in one commit."""
    import torch
    from safetensors.torch import save_file

    folder = out / "ckpt"
    folder.mkdir(parents=True, exist_ok=True)
    adapter = folder / f"step_{step:04d}.safetensors"
    tmp_adapter = adapter.with_suffix(".tmp")
    save_file(lora_tensors(env.lora, torch.bfloat16), str(tmp_adapter), metadata=metadata(cfg, step, m.sha()))
    tmp_adapter.replace(adapter)
    state = folder / "state.pt"
    tmp_state = state.with_suffix(".tmp")
    torch.save(dict(step=step, manifest_sha256=m.sha(), cfg=asdict(cfg),
                    weights=[(d.detach().cpu(), u.detach().cpu()) for d, u in env.lora.weights],
                    optimizer=optimizer.state_dict()), tmp_state)
    tmp_state.replace(state)
    latest = folder / "latest.json"
    write(latest, dict(step=step, adapter=f"step_{step:04d}.safetensors", manifest_sha256=m.sha(), final=final))
    write(out / "train_history.json", history)
    files = {f"{LORA_DIR}/ckpt/{adapter.name}": adapter, f"{LORA_DIR}/ckpt/state.pt": state,
             f"{LORA_DIR}/ckpt/latest.json": latest, f"{LORA_DIR}/train_history.json": out / "train_history.json",
             f"{LORA_DIR}/config.json": out / "config.json"}
    if final:
        files[f"{LORA_DIR}/{ADAPTER_FILE}"] = adapter
    commit(api, LORA_REPO, "model", files, f"[{LORA_DIR}] step {step}", strict=final)


def resume(api: Any, env: Env, optimizer: Any, m: Manifest, out: Path) -> tuple[int, list[Row]]:
    """Load the newest hub checkpoint (if any) into the masters and the optimizer; returns the last finished step."""
    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        latest = json.loads(Path(hf_hub_download(LORA_REPO, f"{LORA_DIR}/ckpt/latest.json", force_download=True)).read_text())
    except EntryNotFoundError:
        say("no checkpoint on the hub, starting from step 0")
        return 0, []
    if latest["manifest_sha256"] != m.sha():
        raise RuntimeError("the hub checkpoint was trained on a different manifest")
    state = torch.load(hf_hub_download(LORA_REPO, f"{LORA_DIR}/ckpt/state.pt", force_download=True), map_location="cpu",
                       weights_only=True)
    if state["step"] != latest["step"]:
        raise RuntimeError("checkpoint state and latest.json disagree")
    with torch.no_grad():
        for (d, u), (sd, su) in zip(env.lora.weights, state["weights"], strict=True):
            d.copy_(sd)
            u.copy_(su)
    optimizer.load_state_dict(state["optimizer"])
    try:
        history = json.loads(Path(hf_hub_download(LORA_REPO, f"{LORA_DIR}/train_history.json", force_download=True)).read_text())
    except EntryNotFoundError:
        history = []
    say(f"resumed from hub step {state['step']}")
    return state["step"], history


def parity(env: Env, cache: Row, m: Manifest, paths: dict[str, Path], cfg: Config) -> Row:
    """Quick structural check at step 0: a zero-init lora equals the bare dit, and the reference changes the output."""
    import torch

    s = Sample(m.pairs[0], FULL, cfg.ref_sizes[-1])
    entry = cache[s.pair.target]
    with torch.no_grad():
        taps = sample_taps(env, [s], m, paths)[0]
        x = torch.randn(entry["tgt"][None].shape, generator=torch.Generator(device="cuda").manual_seed(0), device="cuda",
                        dtype=torch.bfloat16)
        t, ref, grid = x.new_tensor([0.65]), cache[s.pair.ref][f"r{s.ref_size}"][None].cuda(), grid_of(*entry["hw"])
        env.lora.state["on"] = False
        stock = forward(env, x, t, taps, ref, s.ref_size, grid)
        env.lora.state["on"] = True
        hooked = forward(env, x, t, taps, ref, s.ref_size, grid)
        alone = forward(env, x, t, taps, None, s.ref_size, grid)
    gap = ((hooked - stock).float().norm() / stock.float().norm()).item()
    effect = ((hooked - alone).float().norm() / hooked.float().norm()).item()
    if gap > 1e-6 or effect < 1e-3:
        raise RuntimeError(f"parity failed: lora gap {gap}, reference effect {effect}")
    return dict(zero_lora_relative_gap=gap, reference_relative_effect=effect)


def train_stage(args: argparse.Namespace) -> None:
    """Train (or resume) the lora; checkpoints go to the hub every `save_every` steps and at the end."""
    import torch

    cfg = Config(pairs_per_style=args.pairs_per_style, steps=args.steps, grad_ckpt=args.grad_ckpt, compile=args.compile,
                 adain_weight=args.adain_weight, adain_t_max=args.adain_t_max, train_repo=args.train_repo,
                 dynamic_shift={"auto": args.train_repo == RAW, "dynamic": True, "fixed": False}[args.t_shift])
    api, out = hub_api(), args.work / "train"
    if not args.force and hub_has(api, LORA_REPO, "model", f"{LORA_DIR}/{ADAPTER_FILE}"):
        say("final adapter already on the hub, nothing to train")
        return
    m, _, _ = load_inputs(cfg.pairs_per_style, cfg.seed)
    cache = load_cache(m, args.work)
    say(f"cache loaded: {len(cache)} images")
    samples = schedule(m.pairs, cfg)
    paths = fetch_images(list(m.images.values()))
    tune_backends()
    env = setup(cfg)
    optimizer = torch.optim.AdamW(env.lora.params(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    write(out / "config.json", dict(
        training=asdict(cfg), base=cfg.train_repo, base_revision=REVISIONS[cfg.train_repo], raw_revision_encoder_vae=RAW_REV,
        guidance="none: neither transformer config has a guidance embedding; raw uses true cfg at inference only",
        dataset_revisions=dict(krea=DATA_REV, krea_old=OLD_DATA_REV, k1=K1_REV), trigger=TRIGGER,
        manifest=summarize(m), lora_modules=len(env.lora.names), lora_params=sum(p.numel() for p in env.lora.params()),
        lora_key_layout="transformer.<module>.lora_A.weight / lora_B.weight, rank == alpha (scale 1), bf16",
        text_encoding="qwen3-vl taps encoded on the fly with the text encoder resident (cached joint taps ~9 mb each)",
        ref_sizes=cfg.ref_sizes, target="native size, rotary grid per sample", optimizer="torch AdamW fused, fp32 masters",
        gpu=torch.cuda.get_device_name(0), packages=versions(), script_sha256=digest(Path(__file__)),
        hf_repo=f"{LORA_REPO}/{LORA_DIR}"))
    first, history = resume(api, env, optimizer, m, out)
    if first == 0:
        say(f"parity {parity(env, cache, m, paths, cfg)}")
    deadline = args.deadline_min * 60
    begin = monotonic()
    torch.cuda.reset_peak_memory_stats()
    vl_cache: dict[str, Any] = {}
    for step in range(first + 1, cfg.steps + 1):
        batch = samples[(step - 1) * cfg.eff_batch:step * cfg.eff_batch]
        log_step = step % 25 == 0 or step == first + 1
        history.append(train_step(env, optimizer, batch, sample_taps(env, batch, m, paths, vl_cache), cache, m, step,
                                  cfg, sync=log_step))
        row = history[-1]
        if log_step:
            recent = history[-25:]
            ad = [r["adain"] for r in recent if r.get("adain") is not None]
            say(f"step {step}/{cfg.steps} loss {mean(r['loss'] for r in recent):.4f} fm {mean(r['fm'] for r in recent):.4f} "
                f"adain {mean(ad) if ad else float('nan'):.4f} (n {len(ad)}) lr {row['lr']:.2e} "
                f"{mean(r['step_s'] for r in recent):.2f} s/step {row['peak_gib']:.1f} gib (vl_cache {len(vl_cache)})")
        stop = bool(deadline) and monotonic() - begin > deadline
        if step % cfg.save_every == 0 or step == cfg.steps or stop:
            save_checkpoint(api, env, optimizer, cfg, m, step, history, out, final=step == cfg.steps)
        if stop and step < cfg.steps:
            say(f"deadline reached at step {step}; checkpoint pushed, rerun to resume")
            sys.exit(3)
    write(out / "training.json", dict(steps=cfg.steps, resumed_from=first, wall_s=monotonic() - begin,
                                      final_100_loss=mean(r["loss"] for r in history[-100:]), final_100_fm=mean(r["fm"] for r in history[-100:] if "fm" in r),
                                      empty_caption_samples=sum(r["modes"].count(EMPTY) for r in history),
                                      ref_dropped_samples=sum(r["modes"].count(NOREF) for r in history),
                                      ref_size_counts=dict(Counter(s for r in history for s in r["ref_sizes"]))))
    commit(api, LORA_REPO, "model", {f"{LORA_DIR}/training.json": out / "training.json"}, f"[{LORA_DIR}] training receipt")


# ---- eval --------------------------------------------------------------------------------------------------------


def get_adapter(api: Any, work: Path, path: Path | None) -> Path:
    """The final adapter: an explicit path, or the one on the hub."""
    from huggingface_hub import hf_hub_download

    return path or Path(hf_hub_download(LORA_REPO, f"{LORA_DIR}/{ADAPTER_FILE}", force_download=True))


def attach_adapter(pipe: Any, adapter: Path, name: str = "v5") -> int:
    """Load the exported adapter through diffusers and require 256 wrapped linears at scale 1 (checks the key layout)."""
    from safetensors.torch import load_file

    weights = load_file(str(adapter))
    pipe.load_lora_weights(weights, adapter_name=name)
    layers = [m for m in pipe.transformer.modules() if name in getattr(m, "lora_A", {})]
    scales = {float(m.scaling[name]) for m in layers}
    if len(layers) != len([k for k in weights if "lora_A" in k]) or len(layers) != 256 or scales != {1.0}:
        raise RuntimeError(f"{name}: wrapped {len(layers)} linears with scales {scales}")
    return len(layers)


def score(judges: Any, rows: list[Row], refs: dict[str, Any], images: list[Any]) -> list[Row]:
    """FP32 csd / dino leakage / clip-t against the original reference and the bare caption."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    sources = [refs[r["style"]] for r in rows]
    a, b = judges.embed("csd", sources, bs=8), judges.embed("csd", images, bs=8)
    dino = judges.embed("dino", sources + images, bs=8)
    clip = judges.embed("clip", images, bs=8)
    captions = judges.text([r["caption"] for r in rows])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    return [r | dict(csd=float(a[i] @ b[i]), dino_leakage=float(dino[i] @ dino[i + len(rows)]),
                     clip_t=float(clip[i] @ captions[i])) for i, r in enumerate(rows)]


def means(rows: list[Row]) -> Row:
    """Average the judge metrics and latency."""
    return {k: mean(r[k] for r in rows) for k in ("csd", "dino_leakage", "clip_t", "latency_s")} | {"n": len(rows)}


def sheet(rows: list[list[Any]], tile: int = 256) -> Any:
    """A grid of equally sized tiles."""
    from PIL import Image

    out = Image.new("RGB", (tile * max(map(len, rows)), tile * len(rows)), "white")
    for y, row in enumerate(rows):
        for x, im in enumerate(row):
            out.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x * tile, y * tile))
    return out


def eval_stage(args: argparse.Namespace) -> None:
    """Render locked-12 (512 and 384 ref) and the showcase at 8 steps, score against ostris, upload to the hub."""
    import torch
    from PIL import Image, ImageOps

    from chameleon.judges import Judges

    cfg = Config(pairs_per_style=args.pairs_per_style)
    api, out = hub_api(), args.work / "eval"
    if not args.force and hub_has(api, LORA_REPO, "model", f"{LORA_DIR}/eval/summary.json"):
        say("eval summary already on the hub, skipping")
        return
    _, cases, _ = load_inputs(cfg.pairs_per_style, cfg.seed)
    adapter = get_adapter(api, args.work, args.adapter)
    tune_backends()
    turbo = fetch_models(dit=True)
    pipe = load_pipe(turbo, text=True)
    pipe.transformer = load_dit(turbo)
    wrapped = attach_adapter(pipe, adapter)
    say(f"adapter attached: {wrapped} linears at scale 1.0")
    cuda = torch.device("cuda")
    pil = {c.name: rgb(hub_file(c.repo, c.file, c.rev)) for c in cases}
    refs = {c.style: pil[c.name] for c in cases}
    with torch.inference_mode():
        text = {c.name: pipe.encode_prompt(TRIGGER + c.caption, [vl_view(pipe, pil[c.name])], 1, 512, cuda)
                for c in cases}

    def generate(c: Case, side: int) -> Any:
        """One seeded 768 px render with the reference center-fit to side x side."""
        ref = ImageOps.fit(pil[c.name], (side, side), Image.Resampling.LANCZOS)
        embeds, mask = text[c.name]
        return pipe(prompt_embeds=embeds, prompt_embeds_mask=mask, image=ref, reference_max_pixels=side * side,
                    kv_cache=False, height=cfg.resolution, width=cfg.resolution, num_inference_steps=cfg.inference_steps,
                    guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(c.seed)).images[0]

    arms = [("ref512", 512, cases), ("ref384", 384, [c for c in cases if c.group == "locked12"])]
    judges = Judges()
    records: Row = {}
    images: dict[str, list[Any]] = {}
    with torch.inference_mode():
        generate(cases[0], 512)  # warmup, discarded
        for arm, side, group in arms:
            rows, ims = [], []
            for c in group:
                torch.cuda.synchronize()
                begin = monotonic()
                image = generate(c, side)
                torch.cuda.synchronize()
                path = out / "renders" / arm / f"{c.name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
                rows.append(asdict(c) | dict(arm=arm, path=str(path.relative_to(out)), latency_s=monotonic() - begin))
                ims.append(image)
            scored = score(judges, rows, refs, ims)
            records[arm], images[arm] = scored, ims
            say(f"{arm} {means(scored)}")
    locked = {a: means([r for r in records[a] if r["group"] == "locked12"]) for a in records}
    showcase = means([r for r in records["ref512"] if r["group"] == "showcase"])
    delta = lambda a, b: {k: round(a[k] - b[k], 4) for k in ("csd", "dino_leakage", "clip_t")}  # noqa: E731
    summary = dict(status="complete", locked12=locked, showcase_ref512=showcase, ostris=OSTRIS, v4_on_turbo=V4_TURBO,
                   locked12_minus_ostris={a: delta(locked[a], OSTRIS["locked12"]) for a in locked},
                   showcase_minus_ostris=delta(showcase, OSTRIS["showcase"]), wrapped_linears=wrapped,
                   peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    write(out / "records.json", records)
    write(out / "summary.json", summary)
    write(out / "config.json", dict(
        base=TURBO, base_revision=TURBO_REV, adapter_sha256=digest(adapter), steps=cfg.inference_steps, guidance_scale=0.0,
        resolution=cfg.resolution, trigger=TRIGGER, arms=[a[0] for a in arms], ostris_baseline_source="runs/krea2_v4_on_turbo (a100)",
        judges="chameleon.judges csd / dinov2-base / clip vit-l-14, fp32, tf32 off, original full-size ref",
        latency_scope="synchronized batch-one pipeline call with precomputed text: ref vae + 8 steps + decode",
        gpu=torch.cuda.get_device_name(0), packages=versions(), script_sha256=digest(Path(__file__))))
    locked_cases = [c for c in cases if c.group == "locked12"]
    sheet([[pil[c.name], images["ref512"][i], images["ref384"][i]] for i, c in enumerate(locked_cases)]).save(
        out / "locked12_ref_512_384_sheet.jpg", quality=90)
    sheet([[images["ref512"][12 + 5 * s + k] for k in range(5)] for s in range(4)]).save(
        out / "showcase_4x5_sheet.jpg", quality=90)
    push_folder(api, out, LORA_REPO, "model", f"{LORA_DIR}/eval", f"[{LORA_DIR}] eval")


# ---- sref spaces -------------------------------------------------------------------------------------------------


def sref_jobs() -> list[Row]:
    """v3 images (held = eval split) then k1 images (held = 100 seeded styles), at most CAP_IMAGES per style."""
    import numpy as np

    v3 = lines(hub_file(DATA, "metadata_v3.jsonl", DATA_REV))
    k1 = lines(hub_file(K1, "metadata.jsonl", K1_REV))
    styles = sorted({r["style_id"] for r in k1})
    held = set(np.random.default_rng(0).permutation(styles)[:HELD_K1].tolist())
    jobs = [dict(style=r["style_id"], held=r["split"] == "eval", img=v3_img(r)) for r in v3]
    jobs += [dict(style=r["style_id"], held=r["style_id"] in held, img=k1_img(r)) for r in k1]
    seen: Counter[str] = Counter()
    out = []
    for j in jobs:
        seen[j["style"]] += 1
        if seen[j["style"]] <= CAP_IMAGES:
            out.append(j)
    return out


def sref_stage(args: argparse.Namespace) -> None:
    """Fit the 64-d default (pca), fisher default and fisher variant spaces on style tokens read with v5 attached."""
    import numpy as np
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    from chameleon import krea2_sref as ks

    api, out = hub_api(), args.work / "sref"
    if not args.force and hub_has(api, LORA_REPO, "model", f"{LORA_DIR}/sref/fit_stats.json"):
        say("sref spaces already on the hub, skipping")
        return
    adapter = get_adapter(api, args.work, args.adapter)
    tune_backends()
    turbo = fetch_models(dit=True)
    pipe = ks.load_pipeline(str(turbo), processor=processor_dir())
    dit = pipe.transformer
    say(f"v5 attached to {attach_adapter(pipe, adapter)} linears")
    dit.enable_adapters()
    jobs = sref_jobs()
    paths = fetch_images([j["img"] for j in jobs])

    def pixels(job: Row) -> Any:
        im = rgb(paths[job["img"].id]).resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)

    xs: list[Any] = []
    with ThreadPoolExecutor(8) as pool, torch.inference_mode():
        for i in range(0, len(jobs), 32):
            chunk = jobs[i:i + 32]
            inputs = pipe.vl_processor(text=[ks.PICTURE] * len(chunk), images=list(pool.map(pixels, chunk)),
                                       return_tensors="pt", do_rescale=False)
            states = ks.picture_states_batch(pipe, dict(inputs))
            xs.append(ks.style_tokens(dit, states).reshape(len(chunk), -1).cpu().numpy().astype(np.float32))
            if (i // 32) % 10 == 0:
                say(f"extract {i + len(chunk)}/{len(jobs)}")
    del pipe, dit
    torch.cuda.empty_cache()
    x = np.concatenate(xs)
    held = np.array([j["held"] for j in jobs])
    labels = [j["style"] for j in jobs]
    fit_labels = [s for s, h in zip(labels, held, strict=True) if not h]
    held_labels = [s for s, h in zip(labels, held, strict=True) if h]
    x_fit, x_held = x[~held], x[held]
    del x, xs
    say(f"fit {len(x_fit)} images / {len(set(fit_labels))} styles; held {len(x_held)} / {len(set(held_labels))}")
    unit = ks.fit_centroid(x_fit, fit_labels)
    pca_space = ks.calibrate(replace(unit, anchor="zero", loosen=0.0), CODE_NORM)
    ks.save_space(pca_space, out / "space_pca", "default")
    p = ks.pca(x_fit)
    built = ks.build(p, ks.fisher(p, fit_labels, r=FISHER_R, reg=FISHER_REG), fit_labels)
    fisher_space = ks.calibrate(replace(built, anchor="zero", loosen=0.0), CODE_NORM)
    variant = replace(built, anchor="zero", loosen=0.0, strength=VARIANT_STRENGTH * VARIANT_SIZE / built.style_size)
    ks.save_space(replace(fisher_space, encode=None, bias=None), out / "space_fisher", "default")
    ks.save_space(variant, out / "space_fisher", "variant")
    write(out / "fit_stats.json", dict(
        fit_images=len(x_fit), fit_styles=len(set(fit_labels)), held_images=len(x_held), held_styles=len(set(held_labels)),
        adapter_sha256=digest(adapter), cap_images_per_style=CAP_IMAGES, code_norm_at_sw1=CODE_NORM,
        strengths=dict(pca=pca_space.strength, fisher=fisher_space.strength, variant=variant.strength),
        held_between_within=dict(
            pca=ks.within_between((x_held - pca_space.mean) @ pca_space.basis.T, held_labels),
            fisher=ks.within_between(x_held @ variant.encode.T - variant.bias, held_labels)),
        fisher=dict(r=FISHER_R, reg=FISHER_REG), packages=versions(), script_sha256=digest(Path(__file__))))
    push_folder(api, out, LORA_REPO, "model", f"{LORA_DIR}/sref", f"[{LORA_DIR}] sref spaces")


# ---- cli ---------------------------------------------------------------------------------------------------------


def use_run(prefix: str, adapter_name: str) -> None:
    """Point every hub path of the lora run (checkpoints, adapter, eval, sref) at another folder."""
    global LORA_DIR, ADAPTER_FILE
    LORA_DIR, ADAPTER_FILE = prefix, adapter_name


def main() -> None:
    """Dispatch one stage."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("manifest", "cache", "train", "eval", "sref"))
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("V5_WORK", HERE.parent / "runs/krea2_turbo_lora_v5")))
    ap.add_argument("--pairs-per-style", type=int, default=Config.pairs_per_style)
    ap.add_argument("--steps", type=int, default=Config.steps)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (off by default on a 141 gb gpu)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the dit (untested with varying grids)")
    ap.add_argument("--train-repo", default=TURBO, choices=(TURBO, RAW), help="train: frozen dit to train on (default turbo)")
    ap.add_argument("--t-shift", default="auto", choices=("auto", "dynamic", "fixed"),
                    help="train: time shift of the sampled times; auto = raw's dynamic shift on raw, mu 1.15 on turbo")
    ap.add_argument("--run-prefix", default=LORA_DIR, help="hub folder of the run under krea2-style-lora (default v5_turbo)")
    ap.add_argument("--adapter-name", default=ADAPTER_FILE, help="final adapter file name inside the run folder")
    ap.add_argument("--adain-weight", type=float, default=Config.adain_weight, help="train: latent adain loss weight (0 = off)")
    ap.add_argument("--adain-t-max", type=float, default=Config.adain_t_max, help="train: adain only below this shifted time")
    ap.add_argument("--deadline-min", type=float, default=0.0, help="train: checkpoint, push and exit 3 after this long")
    ap.add_argument("--adapter", type=Path, default=None, help="eval / sref: local adapter instead of the hub one")
    ap.add_argument("--force", action="store_true", help="rerun a stage whose result is already on the hub")
    ap.add_argument("--pack", type=Path, default=None, help="manifest: copy the code bundle to this folder")
    ap.add_argument("--push", action="store_true", help="manifest --pack: upload the bundle to the public cache repo")
    args = ap.parse_args()
    use_run(args.run_prefix, args.adapter_name)
    {"manifest": manifest_stage, "cache": cache_stage, "train": train_stage, "eval": eval_stage, "sref": sref_stage}[args.stage](args)


if __name__ == "__main__":
    main()
