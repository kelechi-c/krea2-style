"""chameleon-k2 --sref ideas for cutting copying, one seed, on one RunPod A40 (tools/runpod.sh; RUNPOD_WORK=runs/krea2_ideas/runpod1).

image path (the showcase's 16 references x 2 scenes, variant space, sw 1.5, same seeds / steps / size):
  I0 baseline, all blocks     I1 blocks 10-27     I2 blocks 10-27 with sw x1.75 (I2b: IDEAS_I2B=<multiplier>)
  I3 jigsaw reference (4x4 tiles shuffled before qwen3-vl)   I4 jigsaw + blocks 10-27
  I5 the 96 image tokens of the txt_in output permuted before the 64-d projection
code path (7 codes x 6 shared prompts, sw 1.5):
  C0 current default space   C1 audit refit (plain pca of 1119 style means)   C2 fisher space fit on the same 1119 styles
  C3 C2 + blocks 10-27       C4 C0 + blocks 10-27

  stage    pod: models, judges, the crossed-set images and the audit manifest
  fit      pod: re-read <= 4 images per style of the audit set, fit the fisher code space (C2)
  render   pod: every arm (resumes records.json)
  score    pod: csd / dino / clip-t, within-code and between-code similarity
  sheets   pod: contact sheets
  chart    laptop: tradeoff chart from summary.json
"""
from __future__ import annotations

import gc
import json
import os
import sys
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import mean
from time import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import colab_krea2_sref_showcase as sh  # noqa: E402
import runpod_krea2_neuron_audit as au  # noqa: E402
from chameleon import krea2_sref as ks  # noqa: E402

IN, OUT = Path("/content/inputs"), Path("/content/out/ideas")
SPACE_C0, SPACE_C1, FISHER = Path("/content/space"), Path("/content/space_c1"), OUT / "space_fisher"
SW, STEPS, SIZE = sh.SW, sh.STEPS, sh.SIZE
CAP_IMAGES = 4  # images per style for the fisher fit
FISHER_R, FISHER_REG = 300, 0.03  # the variant space's fit
EXTRA = 271828
GATE = ks.Gate(first_block=10)
IMAGE_ARMS: dict[str, tuple[str, float, int]] = {  # arm: (source of the picture tokens, sw multiplier, first block)
    "I0": ("plain", 1.0, 0), "I1": ("plain", 1.0, 10), "I2": ("plain", 1.75, 10),
    "I3": ("jigsaw", 1.0, 0), "I4": ("jigsaw", 1.0, 10), "I5": ("permute", 1.0, 0)}
if os.environ.get("IDEAS_I2B"):
    IMAGE_ARMS["I2b"] = ("plain", float(os.environ["IDEAS_I2B"]), 10)
CODE_ARMS: dict[str, tuple[str, int]] = {"C0": ("c0", 0), "C1": ("c1", 0), "C2": ("c2", 0), "C3": ("c2", 10), "C4": ("c0", 10)}
SPACES: dict[str, tuple[Path, str]] = {"c0": (SPACE_C0, "default"), "c1": (SPACE_C1, "default"), "c2": (FISHER, "default")}
VARIANTS: dict[str, tuple[Path, str]] = {"c0": (SPACE_C0, "variant")}  # image arms may name one as a 4th field
Row = dict[str, Any]
LABEL = {"I0": "baseline", "I1": "late blocks only", "I2": "late blocks, stronger", "I2b": "late blocks, strongest", "I3": "jigsaw ref",
         "I4": "jigsaw + late blocks", "I5": "tokens shuffled", "C0": "old space (219 styles)", "C1": "refit (1119 styles)",
         "C2": "fisher space", "C3": "fisher + late blocks", "C4": "old + late blocks"}
MEANING = {"baseline": "style tokens reach every dit block", "late blocks only": "style tokens reach dit blocks 10-27 only",
           "late blocks, stronger": "late blocks only, style strength x1.75", "late blocks, strongest": "late blocks only, style strength raised further",
           "jigsaw ref": "reference cut into 4x4 tiles and shuffled before it is read",
           "jigsaw + late blocks": "jigsaw ref with late blocks only", "tokens shuffled": "the 96 image tokens shuffled before the 64-d projection",
           "old space (219 styles)": "the current code space", "refit (1119 styles)": "plain pca refit on 1119 styles",
           "fisher space": "new code space fit with the fisher method on the same 1119 styles", "fisher + late blocks": "fisher space with late blocks only",
           "old + late blocks": "old space with late blocks only"}
CSD_DINO = "csd = style match, higher is better; dino = copying, lower is better"


def say(message: str) -> None:
    """Timestamped progress."""
    sh.say(message)


def code_cases() -> tuple[list[int], list[Row]]:
    """7 codes (the showcase's six plus 271828) and 6 prompts shared by every code (first scene of each showcase code)."""
    codes = [c for c, _ in sh.CODES] + [EXTRA]
    prompts = [dict(prompt=f"p{i + 1}", caption=scenes[0], seed=7001 + 2 * i) for i, (_, scenes) in enumerate(sh.CODES)]
    return codes, prompts


def jigsaw(image: Any, perm: np.ndarray, n: int = 4) -> Any:
    """Cut a picture into n x n tiles and reassemble them in the order perm (a fixed shuffle)."""
    from PIL import Image

    im = image.convert("RGB")
    tw, th = im.width // n, im.height // n
    tiles = [im.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)) for r in range(n) for c in range(n)]
    out = Image.new("RGB", (tw * n, th * n))
    for k, src in enumerate(perm):
        out.paste(tiles[src], ((k % n) * tw, (k // n) * th))
    return out


def permute_tokens(tokens: np.ndarray, mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """Shuffle the image-pad rows of a [108, 6144] txt_in output (positions 6..101) with a fixed rng."""
    idx = np.flatnonzero(mask)
    out = tokens.copy()
    out[idx] = tokens[idx[np.random.default_rng(seed).permutation(len(idx))]]
    return out


# ---- stage / fit ---------------------------------------------------------------------------------------------------


def stage() -> None:
    """Models and judges, the crossed-set images, and the audit manifest (from the public cache repo)."""
    from huggingface_hub import snapshot_download

    token = Path("/hf/token").read_text().strip()
    cache = Path("/content/cache")
    snapshot_download("tensorkelechi/chameleon-krea2-cache", repo_type="dataset", token=token, local_dir=cache,
                      allow_patterns=["inputs/inputs_audit/*"])
    link = Path("/content/inputs_audit")
    if not link.exists():
        link.symlink_to(cache / "inputs/inputs_audit")
    au.stage()


def read_set() -> list[Row]:
    """The audit style set (119 crossed styles + 1000 megastyle styles), at most CAP_IMAGES per style, held-out flagged."""
    import io

    from PIL import Image

    rows = au.crossed_rows()
    data = au.b.snapshot(au.b.DATA, au.b.DATA_REV, "datasets")
    held_crossed = {r["style_id"] for r in rows if r["split"] == "eval"}
    mega = au.read_mega()
    mega_styles = sorted({s for s, _ in mega})
    held_mega = set(np.random.default_rng(0).permutation(mega_styles)[:100].tolist())
    jobs: list[Row] = [dict(style=r["style_id"], held=r["style_id"] in held_crossed,
                            load=lambda p=data / r["file_name"]: Image.open(p).convert("RGB")) for r in rows]
    jobs += [dict(style=f"mega_{s}", held=s in held_mega, load=lambda x=x: Image.open(io.BytesIO(x)).convert("RGB"))
             for s, x in mega]
    seen: dict[str, int] = {}
    out = []
    for j in jobs:
        seen[j["style"]] = seen.get(j["style"], 0) + 1
        if seen[j["style"]] <= CAP_IMAGES:
            out.append(j)
    return out


def fit() -> None:
    """Fisher code space on per-image tokens of the audit style set (held-out styles as in the refit); saves space + stats."""
    import torch
    from concurrent.futures import ThreadPoolExecutor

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
    fit_labels, held_labels = [s for s, h in zip(labels, held, strict=True) if not h], [s for s, h in zip(labels, held, strict=True) if h]
    x_fit, x_held = x[~held], x[held]
    del x
    say(f"fit {len(x_fit)} images / {len(set(fit_labels))} styles; held {len(x_held)} / {len(set(held_labels))}")
    p = ks.pca(x_fit)
    solved = ks.fisher(p, fit_labels, r=FISHER_R, reg=FISHER_REG)
    c0 = ks.load_space(SPACE_C0, "default")
    target = float(np.median([ks.size_of(c0, ks.code_coords(c0, c)) for c in range(1000)])) * c0.strength
    space = ks.calibrate(ks.replace(ks.build(p, solved, fit_labels), anchor="zero", loosen=0.0), target)
    z_held = x_held @ space.encode.T - space.bias
    c1 = ks.load_space(SPACE_C1, "default")
    z_c1 = (x_held - c1.mean) @ c1.basis.T
    stats = dict(
        fit_images=len(x_fit), fit_styles=len(set(fit_labels)), held_images=len(x_held), held_styles=len(set(held_labels)),
        cap_images_per_style=CAP_IMAGES, fisher=dict(r=FISHER_R, reg=FISHER_REG, top_values=[float(v) for v in solved.values[:8]]),
        c0_median_norm_at_sw1=target, c2_strength=space.strength, c2_style_size=space.style_size,
        median_norm_check=float(np.median([ks.size_of(space, ks.code_coords(space, c)) for c in range(1000)])) * space.strength,
        held_between_within_c2=ks.within_between(z_held, held_labels),
        held_between_within_c1_same_held_set=ks.within_between(z_c1, held_labels),
        held_between_within_c0_same_held_set=ks.within_between((x_held - c0.mean) @ c0.basis.T, held_labels),
        note="c2 coordinates are the fisher codes (encode @ tokens - bias); c0 / c1 are the pca coordinates; held images <= 4 per style")
    ks.save_space(ks.replace(space, encode=None, bias=None), FISHER, "default")
    sh.write(FISHER / "fit_stats.json", stats)
    say(f"fisher space saved: {stats['held_between_within_c2']} c1 {stats['held_between_within_c1_same_held_set']}")


# ---- render --------------------------------------------------------------------------------------------------------


def render() -> None:
    """Every arm of the image and code paths; records.json is rewritten after each render (resume by (arm, name))."""
    import torch
    from PIL import Image

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cuda = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((IN / "cases.json").read_text())
    picture, _ = sh.cases()
    codes, prompts = code_cases()
    variants = {k: ks.load_space(*v) for k, v in VARIANTS.items()}
    spaces = {k: ks.load_space(*SPACES[k]) for k in dict.fromkeys(v[0] for v in CODE_ARMS.values())}
    refs = {r["style"]: Image.open(IN / "refs" / f"{r['style']}.png").convert("RGB") for r in spec["refs"]}
    perm = np.random.default_rng(0).permutation(16)
    gpu = torch.cuda.get_device_properties(0)
    sh.write(OUT / "config.json", dict(
        platform="runpod", gpu=gpu.name, model_revision=sh.TURBO_REV, ostris_revision=sh.OSTRIS_REV, processor_revision=sh.PROCESSOR_REV,
        resolution=SIZE, steps=STEPS, guidance_scale=0.0, sw=SW, seed_rule="showcase seeds; code prompts share seeds across codes",
        image_arms={k: dict(tokens=v[0], sw_multiplier=v[1], first_block=v[2], space=(v[3:] or ("c0",))[0]) for k, v in IMAGE_ARMS.items()},
        code_arms={k: dict(space=v[0], first_block=v[1]) for k, v in CODE_ARMS.items()}, codes=codes, prompts=prompts,
        jigsaw=dict(grid=4, order=perm.tolist()), permute_seed=0, fisher_dir=str(FISHER),
        strengths={k: s.strength for k, s in spaces.items()} | {f"variant_{k}": v.strength for k, v in variants.items()},
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), module_sha256=sha256(Path(ks.__file__).read_bytes()).hexdigest(),
        packages={n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "numpy")}, refs=spec["refs"]))

    pipe, dit = au.load_models()
    with torch.inference_mode():
        mask = au.image_mask(pipe, refs["s01"]).numpy()
        tokens: dict[str, dict[str, np.ndarray]] = {}
        for s, im in refs.items():
            plain = ks.style_tokens(dit, ks.picture_states(pipe, im)[None])[0].cpu().numpy()
            jig = ks.style_tokens(dit, ks.picture_states(pipe, jigsaw(im, perm))[None])[0].cpu().numpy()
            tokens[s] = dict(plain=plain, jigsaw=jig, permute=permute_tokens(plain, mask))
        text = {r["name"]: tuple(t.cpu() for t in pipe.encode_prompt(r["caption"], None, 1, 512, cuda)) for r in picture}
        text |= {f"{p['prompt']}": tuple(t.cpu() for t in pipe.encode_prompt(p["caption"], None, 1, 512, cuda)) for p in prompts}
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()
    jigsaw(refs["s01"], perm).save(OUT / "jigsaw_example.png")

    path = OUT / "records.json"
    records: list[Row] = json.loads(path.read_text()) if path.exists() else []
    done = {(r["arm"], r["name"]) for r in records}
    cells: list[Row] = []
    for arm, (src, mult, block, *rest) in IMAGE_ARMS.items():
        v = variants[rest[0] if rest else "c0"]
        for c in picture:
            z = ks.picture_coords(v, tokens[c["style"]][src])
            cells.append(dict(kind="image", arm=arm, gate=block, style=c["style"], caption=c["caption"], seed=c["seed"], name=c["name"],
                              text=c["name"], block=ks.block_from_coords(v, z, SW * mult, v.loosen), sw=SW * mult))
    for arm, (space, block) in CODE_ARMS.items():
        for code in codes:
            for p in prompts:
                cells.append(dict(kind="code", arm=arm, gate=block, code=code, prompt=p["prompt"], caption=p["caption"], seed=p["seed"],
                                  name=f"code{code}_{p['prompt']}", text=p["prompt"], sw=SW,
                                  block=ks.sref_from_code(spaces[space], code, SW)))
    order = np.random.default_rng(1).permutation(len(cells))  # arms interleaved, so a stop leaves every arm partly done
    begin = time()
    for n, k in enumerate(order):
        cell = cells[k]
        if (cell["arm"], cell["name"]) in done:
            continue
        embeds, m = (t.to(cuda) for t in text[cell["text"]])
        out = OUT / "renders" / cell["arm"] / f"{cell['name']}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        t0 = time()
        image = ks.sample(pipe, embeds, m, cell["seed"], cell["block"], SIZE, STEPS, ks.Gate(first_block=cell["gate"]))
        torch.cuda.synchronize()
        image.save(out)
        records.append({k2: v for k2, v in cell.items() if k2 not in ("block", "text")}
                       | dict(path=str(out.relative_to(OUT)), latency_s=time() - t0))
        if len(records) % 10 == 0:
            sh.write(path, records)
            say(f"render {n + 1}/{len(cells)} {time() - begin:.0f}s")
    sh.write(path, records)
    say("render done")


# ---- score / sheets / chart ----------------------------------------------------------------------------------------


def score() -> None:
    """fp32 judges: image arms vs the unedited reference; code arms within-code and between-code similarity."""
    import torch
    from PIL import Image

    from chameleon.judges import Judges

    records: list[Row] = json.loads((OUT / "records.json").read_text())
    spec = json.loads((IN / "cases.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges = Judges()
    images = [Image.open(OUT / r["path"]).convert("RGB") for r in records]
    emb = {j: judges.embed(j, images, bs=8) for j in ("csd", "dino")}
    clip, caps = judges.embed("clip", images, bs=8), judges.text([r["caption"] for r in records])
    refs = {r["style"]: Image.open(IN / "refs" / f"{r['style']}.png").convert("RGB") for r in spec["refs"]}
    names = list(refs)
    ref_emb = {j: judges.embed(j, [refs[s] for s in names], bs=8) for j in ("csd", "dino")}
    for i, r in enumerate(records):
        r["clip_t"] = float(clip[i] @ caps[i])
        if r["kind"] == "image":
            for j in ("csd", "dino"):
                r[j] = float(emb[j][i] @ ref_emb[j][names.index(r["style"])])
    table: Row = {}
    base = {r["name"]: r for r in records if r["arm"] == "I0"}
    for arm in dict.fromkeys(r["arm"] for r in records):
        ids = [i for i, r in enumerate(records) if r["arm"] == arm]
        rs = [records[i] for i in ids]
        row: Row = dict(n=len(rs), latency_s=mean(r["latency_s"] for r in rs), clip_t=mean(r["clip_t"] for r in rs))
        if rs[0]["kind"] == "image":
            row |= {k: mean(r[k] for r in rs) for k in ("csd", "dino")}
            row["sw"] = rs[0]["sw"]
            for k in ("csd", "dino", "clip_t"):  # paired difference to I0 over the 32 renders, with its standard error
                d = np.array([r[k] - base[r["name"]][k] for r in rs])
                row[f"d_{k}_vs_I0"] = float(d.mean())
                row[f"d_{k}_vs_I0_se"] = float(d.std(ddof=1) / np.sqrt(len(d))) if arm != "I0" else 0.0
            row["per_style"] = {s: dict(csd=mean(r["csd"] for r in rs if r["style"] == s), dino=mean(r["dino"] for r in rs if r["style"] == s))
                                for s in names}
        else:
            sims = {j: (emb[j][ids] @ emb[j][ids].T).numpy() for j in ("csd", "dino")}
            pairs = list(combinations(range(len(rs)), 2))
            within = [(a, b) for a, b in pairs if rs[a]["code"] == rs[b]["code"]]
            between = [(a, b) for a, b in pairs if rs[a]["code"] != rs[b]["code"] and rs[a]["prompt"] == rs[b]["prompt"]]
            for lab, chosen in (("within", within), ("between", between)):
                for j in ("csd", "dino"):
                    row[f"{lab}_{j}"] = float(mean(float(sims[j][a, b]) for a, b in chosen))
            first = {rs[a]["code"]: a for a in range(len(rs)) if rs[a]["prompt"] == "p1"}
            for a, r in enumerate(rs):
                for j in ("csd", "dino"):
                    r[f"{j}_p1"] = float(sims[j][a, first[r["code"]]])
            row["within_csd_by_code"] = {str(c): float(mean(float(sims["csd"][a, b]) for a, b in within if rs[a]["code"] == c))
                                        for c in sorted({r["code"] for r in rs})}
            row["within_dino_by_code"] = {str(c): float(mean(float(sims["dino"][a, b]) for a, b in within if rs[a]["code"] == c))
                                         for c in sorted({r["code"] for r in rs})}
        table[arm] = row
        say(f"{arm}: " + " ".join(f"{k} {v:.3f}" for k, v in row.items() if isinstance(v, float)))
    sh.write(OUT / "summary.json", dict(arms=table, renders=len(records),
                                        note="one seed; image arms n=32 (16 refs x 2 scenes), code arms n=42 (7 codes x 6 shared prompts)"))
    sh.write(OUT / "records_scored.json", records)


def sheets() -> None:
    """One sheet per reference (ref left of each row, arms across) and per code (arms across, one row per prompt); plus index.md."""
    from PIL import Image, ImageDraw, ImageFont

    records = json.loads((OUT / "records_scored.json").read_text())
    by = {(r["arm"], r["name"]): r for r in records}
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    tile, gap, head = 256, 10, 30
    folder = OUT / "sheets"
    folder.mkdir(parents=True, exist_ok=True)

    def wrap(text: str, width: int) -> list[str]:
        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        out, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and probe.textlength(trial, font=small) > width:
                out.append(line)
                line = word
            else:
                line = trial
        return out + [line]

    def page(file: str, rows: list[tuple[str, Path | None]], arms: list[str], keys: tuple[str, str]) -> None:
        lead = 1 if any(ref for _, ref in rows) else 0
        width = gap + (len(arms) + lead) * (tile + gap)
        lines = wrap(" . ".join([f"{LABEL[a]} = {MEANING[LABEL[a]]}" for a in arms] + [CSD_DINO]), width - 2 * gap)
        sheet = Image.new("RGB", (width, head + len(rows) * (tile + 22 + gap) + 8 + 17 * len(lines)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, line in enumerate(lines):
            draw.text((gap, head + len(rows) * (tile + 22 + gap) + 4 + 17 * i), line, font=small, fill="#555555")
        if lead:
            draw.text((gap, 6), "ref", font=font, fill="black")
        for k, a in enumerate(arms):
            draw.text((gap + (k + lead) * (tile + gap), 6), LABEL[a], font=font, fill="black")
        for j, (name, ref) in enumerate(rows):
            y = head + j * (tile + 22 + gap)
            if ref:
                with Image.open(ref) as im:
                    sheet.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (gap, y))
            for k, a in enumerate(arms):
                if (a, name) not in by:
                    continue
                r, x = by[(a, name)], gap + (k + lead) * (tile + gap)
                with Image.open(OUT / r["path"]) as im:
                    sheet.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
                if keys[0] in r and r.get("prompt") != "p1":
                    draw.text((x, y + tile + 3), f"csd {r[keys[0]]:.3f}  dino {r[keys[1]]:.3f}", font=small, fill="#555555")
        sheet.save(folder / file, quality=90, optimize=True)

    index = ["# sheets", "", "image sheets: reference at the left of each row, then one render per arm; under each render csd and dino to the "
             "unedited reference (csd higher = more style, dino lower = less copying). rows are the two scenes.", ""]
    arms = [a for a in IMAGE_ARMS if any(r["arm"] == a for r in records)]
    labels = {r["style"]: r["label"] for r in json.loads((IN / "cases.json").read_text())["refs"]}
    for style, label in labels.items():
        rows = [(f"{style}_{k}", IN / "refs" / f"{style}.png") for k in (1, 2)]
        page(f"image_{style}.jpg", rows, arms, ("csd", "dino"))
        index.append(f"- sheets/image_{style}.jpg: {label}, arms: {', '.join(LABEL[a] for a in arms)}; two scenes")
    index += ["", "## glossary", ""] + [f"- {k}: {v}" for k, v in MEANING.items() if k in {LABEL[a] for a in list(IMAGE_ARMS) + list(CODE_ARMS)}]
    index += [f"- {CSD_DINO}", "- code sheets: no reference exists, so csd / dino under a code render compare it with the same code's first-prompt render in that arm", "", "code sheets: one row per shared prompt (p1..p6), arms across; under each render csd and dino to the same code's p1 render "
              "in that arm (the p1 row is the anchor and has no numbers; no reference exists for a code).", ""]
    codes = [EXTRA] + [c for c, _ in sh.CODES]
    for code in codes:
        rows = [(f"code{code}_p{i}", None) for i in range(1, 7)]
        page(f"code_{code}.jpg", rows, list(CODE_ARMS), ("csd_p1", "dino_p1"))
        index.append(f"- sheets/code_{code}.jpg: code {code}" + (" (the copying code)" if code == EXTRA else "") + f", arms: {', '.join(LABEL[a] for a in CODE_ARMS)}")
    (OUT / "index.md").write_text("\n".join(index) + "\n")
    say(f"wrote {len(labels) + len(codes)} sheets")


def chart(folder: Path | None = None) -> None:
    """Two panels (image, code): csd vs dino, one point per arm; the code panel is annotated with between-code csd."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = folder or ROOT / "runs/krea2_ideas"
    arms = json.loads((d / "summary.json").read_text())["arms"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), dpi=140)
    for a, r in arms.items():
        k, x, y = (0, "csd", "dino") if "csd" in r else (1, "within_csd", "within_dino")
        ax[k].scatter(r[x], r[y], c="#c4552d" if a in ("I0", "C0") else "#4a5560", s=70, marker="*" if a in ("I0", "C0") else "o")
        label = LABEL[a] + (f" (between {r['between_csd']:.3f})" if k else "")
        ax[k].annotate(label, (r[x], r[y]), fontsize=8, xytext=(5, 4), textcoords="offset points")
    ax[0].set(xlabel="csd to the unedited reference (higher = more style)", ylabel="dino to the reference (lower = less copying)",
              title="image path: 16 refs x 2 scenes")
    ax[1].set(xlabel="within-code csd (same code, different prompts)", ylabel="within-code dino (content leak)",
              title="code path: 7 codes x 6 prompts (brackets: between-code csd,\nlower = more distinct)")
    for x in ax:
        x.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(d / "tradeoff.png")


if __name__ == "__main__":
    {"stage": stage, "fit": fit, "render": render, "score": score, "sheets": sheets, "chart": chart}[sys.argv[1]]()
