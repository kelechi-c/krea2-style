"""chameleon-k2 code spaces refit on krea-only styles (the 219-style v3 set + the k1 1000-style set), benchmarked against the old ones.

same harness, codes, prompts, seeds, judges and settings as runpod_krea2_ideas.py (one A40, 768 px, 8 steps, guidance 0, sw 1.5).
spaces (all fit on per-image style tokens with the ostris adapter on, <= 4 images per style; held out: v3 eval styles + 100 k1 styles):
  K1 pca default space (style-mean pca, the old default's recipe), anchor / loosen copied from the old default, median code norm = old
  K2 fisher space (r 300, reg .03, anchor zero, loosen 0: the ideas C2 recipe), median code norm = old
  KV fisher variant (image path): encoder + basis, strength set so a picture injects the same norm as the old variant
arms: code path C0 (old default, re-rendered as a same-pod control), K1, K2; image path I0 (old variant), I6 (KV).
old C1 (1119-style refit) and C2 (1119-style fisher) scores come from runs/krea2_ideas/summary.json (same cells, other pod).

  stage    pod: ideas stage + k1 pngs/metadata from hf
  fit      pod: extract tokens, fit K1 / K2 / KV, held-out stats
  render | score | sheets   pod: the ideas harness with the arms above
  chart    laptop
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from time import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import runpod_krea2_ideas as idx  # noqa: E402
from chameleon import krea2_sref as ks  # noqa: E402

K1_REPO, K1_DIR = "tensorkelechi/krea2-style-refs-k1", Path("/content/k1")
OUT = Path("/content/out/k1space")
K1, K2 = OUT / "space_pca", OUT / "space_fisher"
HELD_K1 = 100
Row = dict[str, Any]

idx.OUT = OUT
idx.SPACES = {"c0": (idx.SPACE_C0, "default"), "k1": (K1, "default"), "k2": (K2, "default")}
idx.VARIANTS = {"c0": (idx.SPACE_C0, "variant"), "kv": (K2, "variant")}
idx.CODE_ARMS = {"C0": ("c0", 0), "K1": ("k1", 0), "K2": ("k2", 0)}
idx.IMAGE_ARMS = {"I0": ("plain", 1.0, 0), "I6": ("plain", 1.0, 0, "kv")}
idx.LABEL |= {"K1": "k1 pca space", "K2": "k1 fisher space", "I6": "k1 fisher variant"}
idx.MEANING |= {"k1 pca space": "style-mean pca on 219 krea styles + 1000 k1 styles (old default recipe)",
                "k1 fisher space": "fisher fit on the same krea-only styles (ideas C2 recipe)",
                "k1 fisher variant": "picture path through the k1 fisher encoder"}


def participation(sd: np.ndarray) -> float:
    """Participation ratio of the variances sd**2 (old default: 37.2, 1119-style refit: 17.5)."""
    v = sd.astype(np.float64) ** 2
    return float(v.sum() ** 2 / (v ** 2).sum())


def say(message: str) -> None:
    """Timestamped progress."""
    idx.say(message)


def stage() -> None:
    """Ideas stage (models, judges, v3 images, refs, old spaces) plus the k1 renders."""
    from huggingface_hub import snapshot_download

    idx.stage()
    token = Path("/hf/token").read_text().strip()
    snapshot_download(K1_REPO, repo_type="dataset", token=token, local_dir=K1_DIR, allow_patterns=["metadata.jsonl", "images/*.png"])
    say(f"stage k1 done ({len(list((K1_DIR / 'images').glob('*.png')))} pngs)")


def read_set() -> list[Row]:
    """v3 rows (held = eval split) + k1 rows (held = 100 random styles), <= CAP_IMAGES per style."""
    from PIL import Image

    rows = idx.au.crossed_rows()
    data = idx.au.b.snapshot(idx.au.b.DATA, idx.au.b.DATA_REV, "datasets")
    jobs: list[Row] = [dict(style=r["style_id"], held=r["split"] == "eval",
                            load=lambda p=data / r["file_name"]: Image.open(p).convert("RGB")) for r in rows]
    k1 = [json.loads(line) for line in (K1_DIR / "metadata.jsonl").read_text().splitlines() if line.strip()]
    k1 = [r for r in k1 if (K1_DIR / r["file_name"]).is_file()]
    styles = sorted({r["style_id"] for r in k1})
    held = set(np.random.default_rng(0).permutation(styles)[:HELD_K1].tolist())
    jobs += [dict(style=r["style_id"], held=r["style_id"] in held,
                  load=lambda p=K1_DIR / r["file_name"]: Image.open(p).convert("RGB")) for r in k1]
    seen: dict[str, int] = {}
    out = []
    for j in jobs:
        seen[j["style"]] = seen.get(j["style"], 0) + 1
        if seen[j["style"]] <= idx.CAP_IMAGES:
            out.append(j)
    return out


def fit() -> None:
    """Extract per-image style tokens once; fit K1 (pca default), K2 (fisher default) and KV (fisher variant)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor

    au = idx.au
    torch.backends.cuda.matmul.allow_tf32 = True
    jobs = read_set()
    say(f"set: {len(jobs)} images, {len({j['style'] for j in jobs})} styles, {sum(j['held'] for j in jobs)} held-out images")
    pipe, dit = au.load_models()
    xs: list[np.ndarray] = []
    begin = time()
    with ThreadPoolExecutor(au.DECODE_THREADS) as pool, torch.inference_mode():
        for i in range(0, len(jobs), au.BATCH):
            chunk = jobs[i:i + au.BATCH]
            states = au.vl_states(pipe, au.vl_inputs(pipe, [j["load"] for j in chunk], pool))
            xs.append(ks.style_tokens(dit, states).reshape(len(chunk), -1).cpu().numpy().astype(np.float32))
            if (i // au.BATCH) % 10 == 0:
                say(f"extract {i + len(chunk)}/{len(jobs)} {(i + len(chunk)) / (time() - begin):.1f} img/s")
    del pipe, dit
    gc.collect()
    torch.cuda.empty_cache()
    x = np.concatenate(xs)
    del xs
    held = np.array([j["held"] for j in jobs])
    labels = [j["style"] for j in jobs]
    fit_labels = [s for s, h in zip(labels, held, strict=True) if not h]
    held_labels = [s for s, h in zip(labels, held, strict=True) if h]
    x_fit, x_held = x[~held], x[held]
    del x
    say(f"fit {len(x_fit)} images / {len(set(fit_labels))} styles; held {len(x_held)} / {len(set(held_labels))}")

    c0, c0v = ks.load_space(idx.SPACE_C0, "default"), ks.load_space(idx.SPACE_C0, "variant")
    target = float(np.median([ks.size_of(c0, ks.code_coords(c0, c)) for c in range(1000)])) * c0.strength

    unit = ks.fit_centroid(x_fit, fit_labels)
    k1 = ks.calibrate(ks.replace(unit, anchor=c0.anchor, loosen=c0.loosen), target)
    ks.save_space(k1, K1, "default")

    p = ks.pca(x_fit)
    solved = ks.fisher(p, fit_labels, r=idx.FISHER_R, reg=idx.FISHER_REG)
    built = ks.build(p, solved, fit_labels)
    k2 = ks.calibrate(ks.replace(built, anchor="zero", loosen=0.0), target)
    kv = ks.replace(built, anchor=c0v.anchor, loosen=c0v.loosen, strength=c0v.strength * c0v.style_size / built.style_size)
    ks.save_space(ks.replace(k2, encode=None, bias=None), K2, "default")
    ks.save_space(kv, K2, "variant")
    del p

    def pca_coords(s: Any) -> np.ndarray:
        return (x_held - s.mean) @ s.basis.T

    def median_norm(s: Any) -> float:
        return float(np.median([ks.size_of(s, ks.code_coords(s, c)) for c in range(1000)])) * s.strength

    stats = dict(
        fit_images=len(x_fit), fit_styles=len(set(fit_labels)), held_images=len(x_held), held_styles=len(set(held_labels)),
        cap_images_per_style=idx.CAP_IMAGES, held_k1_styles=HELD_K1, c0_median_norm_at_sw1=target,
        median_norm_check=dict(k1=median_norm(k1), k2=median_norm(k2)),
        strengths=dict(k1=k1.strength, k2=k2.strength, kv=kv.strength, c0=c0.strength, c0_variant=c0v.strength),
        style_size=dict(kv=built.style_size, c0_variant=c0v.style_size),
        fisher=dict(r=idx.FISHER_R, reg=idx.FISHER_REG, top_values=[float(v) for v in solved.values[:8]]),
        k1_pca=dict(participation_ratio_top64=participation(unit.sd), c0_participation_ratio_top64=participation(c0.sd)),
        held_between_within=dict(
            k1_pca=ks.within_between(pca_coords(k1), held_labels), k2_fisher=ks.within_between(x_held @ kv.encode.T - kv.bias, held_labels),
            c0_pca=ks.within_between(pca_coords(c0), held_labels), c0_variant=ks.within_between(x_held @ c0v.encode.T - c0v.bias, held_labels)),
        note="pca rows use pca coordinates, fisher rows the encoder coordinates; compare like with like")
    idx.sh.write(OUT / "fit_stats.json", stats)
    say(f"spaces saved; held between/within {json.dumps(stats['held_between_within'])}")


def chart() -> None:
    """Tradeoff chart from the pulled summary."""
    idx.chart(ROOT / "runs/krea2_k1_space")


if __name__ == "__main__":
    {"stage": stage, "fit": fit, "render": idx.render, "score": idx.score, "sheets": idx.sheets, "chart": chart}[sys.argv[1]]()
