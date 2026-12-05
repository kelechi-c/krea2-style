"""steering test: do the clean neurons / sae latents of the style path move style and copying independently?

cases that copy: 12 locked image styles on the raw-token path (tokens x sw) and 7 integer codes (sw 1.5, default space), krea-2-turbo +
ostris lora, 768 px, 8 steps, guidance 0. arms edit the style tokens once per style / code, never the prompt path:
  neuron arms (tin_h, image path only: codes never pass through txt_in): content-clean units mean-ablated, style-clean units x1.5, both
  sae arms (tin_out latents, image and codes): content latents zeroed, style latents x1.5, both; the sae error term is always kept
  random controls: the same number of random units / alive latents for each

  render       pod: all cells, all arms, records.json after every cell (stop any time, score what exists)
  score        pod: fp32 judges on the rendered cells -> summary.json
  sheets       pod: one comparison sheet for images and one for codes
"""
from __future__ import annotations

import json
import os
import sys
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
import runpod_krea2_neuron_audit as au  # noqa: E402
from chameleon import neuron_audit as na  # noqa: E402

SAE_DIR, OUT = Path("/content/out/sae"), Path("/content/out/steer")
CACHE = Path("/content/cache")
CAP, FACTOR, SW_CODE = 500, 1.5, 1.5
CODES = (80801, 515099, 902104, 1415926, 333777, 884210, 271828)
NEURON_ARMS = ("n_content", "n_style", "n_both", "n_rand_content", "n_rand_style", "n_rand_both")
SAE_ARMS = ("s_content", "s_style", "s_both", "s_rand_content", "s_rand_style", "s_rand_both")
Row = dict[str, Any]
REP0 = os.environ.get("STEER_REP0") == "1"  # seed A only (budget)
CODE_PROMPTS = int(os.environ.get("STEER_CODE_PROMPTS", "4"))  # prompts per code (budget)
NEURON_ONLY = os.environ.get("STEER_NEURON_ONLY") == "1"  # image path, neuron arms, seed A only (the sae is on hold)


def say(message: str) -> None:
    """Timestamped progress."""
    sh.say(message)


def pick(dens: np.ndarray, es: np.ndarray, ec: np.ndarray, ps: np.ndarray, pc: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """(style-clean, content-clean) unit indices by the pre-registered rule, at most CAP each by margin; fallback flag."""
    v = na.classify(dens, es, ec, ps, pc)
    s = np.flatnonzero(v.style_clean)
    c = np.flatnonzero(v.content_clean)
    fallback = len(s) == 0 or len(c) == 0
    if len(s) == 0:
        s = np.argsort(-(es - ec))[:50]
    if len(c) == 0:
        c = np.argsort(-(ec - es))[:50]
    return s[np.argsort(-(es - ec)[s])][:CAP], c[np.argsort(-(ec - es)[c])][:CAP], fallback


def selections(alive_latents: np.ndarray) -> Row:
    """Index sets of every arm, with random controls of matching size drawn from all units / alive latents."""
    rng = np.random.default_rng(7)
    out: Row = {}
    z = np.load(CACHE / "audit/analysis.npz")
    ns, nc, nfb = pick(z["tin_h__density"], z["tin_h__eta_style"], z["tin_h__eta_subject"], z["tin_h__p_style"], z["tin_h__p_subject"])
    a = np.load(SAE_DIR / "analysis.npz")
    ss, sc, sfb = pick(a["density"], a["eta_style"], a["eta_subject"], a["p_style"], a["p_subject"])
    for name, s, c, pool in (("n", ns, nc, np.arange(6144)), ("s", ss, sc, alive_latents)):
        r_s = rng.choice(pool, len(s), replace=False)
        r_c = rng.choice(np.setdiff1d(pool, r_s), len(c), replace=False)
        out[name] = dict(style=s, content=c, rand_style=r_s, rand_content=r_c)
    out["fallback"] = dict(neurons=bool(nfb), latents=bool(sfb))
    return out


@contextmanager
def tin_h_edit(dit: Any, mask: Any, replace: Any, scale: Any, img_mean: Any, rest_mean: Any) -> Any:
    """Pre-hook on txt_in.linear_2: mean-replace `replace` units, multiply `scale` units by FACTOR (style forward only)."""
    import torch

    def hook(_: Any, args: Any) -> Any:
        x = args[0].clone()
        if replace is not None and len(replace):
            fill = torch.where(mask[:, None], img_mean[replace][None], rest_mean[replace][None])
            x[..., replace] = fill[None].to(x.dtype)
        if scale is not None and len(scale):
            x[..., scale] = x[..., scale] * FACTOR
        return (x,) + tuple(args[1:])

    handle = dit.txt_in.linear_2.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def arm_sets(arm: str, sel: Row) -> tuple[Any, Any]:
    """(units to zero / replace, units to scale) for an arm name like s_both or n_rand_content."""
    kind, _, what = arm.partition("_")
    s = sel[kind]
    rand = what.startswith("rand_")
    what = what.removeprefix("rand_")
    key = lambda n: ("rand_" if rand else "") + n  # noqa: E731
    return (s[key("content")] if what in ("content", "both") else None, s[key("style")] if what in ("style", "both") else None)


def cells() -> list[Row]:
    """Render cells: image (12 styles x 2 prompts x sw 1.5 x 2 seeds, plus sw 1 with the locked prompt) and code cells."""
    locked = json.loads((CACHE / "inputs/inputs_audit/cases.json").read_text())["locked12"]
    extra, extra_seed = b.PROMPTS["lighthouse"]
    out: list[Row] = []
    for c in locked:
        for prompt, caption, seed in (("locked", c["caption"], c["seed"]), ("lighthouse", extra, extra_seed)):
            for sw, seeds, on in ((1.5, (0, 1), True), (1.0, (0,), prompt == "locked")):
                if on:
                    out += [dict(kind="image", style=c["style"], prompt=prompt, caption=caption, sw=sw, seed=seed + 1000 * s, rep=s)
                            for s in seeds]
    for code in CODES:
        for key, (caption, seed) in list(b.PROMPTS.items())[:CODE_PROMPTS]:
            out += [dict(kind="code", code=code, prompt=key, caption=caption, sw=SW_CODE, seed=seed + 1000 * s, rep=s) for s in (0, 1)]
    for i, r in enumerate(out):
        r["name"] = f"{r['kind']}__{r.get('style') or r.get('code')}__{r['prompt']}__sw{r['sw']}__r{r['rep']}"
    order = np.random.default_rng(3).permutation(len(out))
    return [out[i] for i in order]


def render() -> None:
    """Render every cell under every arm; write records.json after each cell."""
    import torch
    from chameleon import krea2_sref as ks
    from chameleon import sae as S

    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(SAE_DIR / "sae.pt", map_location="cuda")
    sae = S.TopKSae(ck["d"], ck["m"], ck["k"], ck.get("proj_dim")).cuda()
    sae.load_state_dict(ck["sae"])
    sae.eval()
    dens = np.load(SAE_DIR / "analysis.npz")["density"]
    sel = selections(np.flatnonzero(dens >= na.DENSITY))
    plan = {k: {a: [int(i) for i in v] for a, v in sel[k].items()} for k in ("n", "s")} | dict(fallback=sel["fallback"])
    sh.write(OUT / "selection.json", plan)
    # dataset means of tin_h (replacement values) and of the token block (offset for code blocks)
    stats = np.load(CACHE / "audit/stats_crossed.npz")
    img_mean = torch.from_numpy(stats["tin_h__mean"].mean(0)).cuda()
    rest_mean = torch.from_numpy(stats["tin_h__rest"].astype(np.float32).mean(0)).cuda()
    lab = json.loads((SAE_DIR / "labels.json").read_text())
    tokens = np.load(SAE_DIR / "tokens.npy", mmap_mode="r")
    crossed = np.flatnonzero(np.asarray(lab["set"]) == "crossed")
    block_mean = torch.from_numpy(np.asarray(tokens[crossed], dtype=np.float32).mean(0)).cuda()
    mask = torch.tensor(lab["image_token"]).cuda()
    todo = [c for c in cells() if (c["kind"] == "image" or not NEURON_ONLY) and (c["rep"] == 0 or not (REP0 or NEURON_ONLY))]
    if not (OUT / "records.json").exists() and (CACHE / "steer").exists():  # resume from the hf copy of an earlier pod
        import shutil
        shutil.copytree(CACHE / "steer", OUT, dirs_exist_ok=True)
    records: list[Row] = json.loads((OUT / "records.json").read_text()) if (OUT / "records.json").exists() else []
    finished = {(r["name"], r["arm"]) for r in records}
    refs = {c["style"]: b.rgb(CACHE / "inputs/refs12" / f"{c['style']}.png") for c in
            json.loads((CACHE / "inputs/inputs_audit/cases.json").read_text())["locked12"]}
    default = ks.load_space(CACHE / "inputs/space", "default")
    gpu = torch.cuda.get_device_properties(0)
    sh.write(OUT / "config.json", dict(
        platform="runpod", gpu=gpu.name, model_revision=sh.TURBO_REV, ostris_revision=sh.OSTRIS_REV, processor_revision=sh.PROCESSOR_REV,
        sw_code=SW_CODE, factor=FACTOR, cap=CAP, arms=("none",) + NEURON_ARMS + SAE_ARMS, cells=len(todo), selection_sizes={
            k: {a: len(v) for a, v in plan[k].items()} for k in ("n", "s")} | dict(fallback=plan["fallback"]),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), sae=str(SAE_DIR / "sae.pt"),
        packages={n: version(n) for n in ("torch", "diffusers", "transformers", "numpy")},
        expectation="gating blocks, step gating and neuron ablation showed no free lunch before; a null is plausible"))

    pipe, dit = au.load_models()
    with torch.inference_mode():
        states = {s: ks.picture_states(pipe, im) for s, im in refs.items()}
        text = {r["name"]: tuple(t.cpu() for t in pipe.encode_prompt(r["caption"], None, 1, 512, torch.device("cuda"))) for r in todo}
    pipe.text_encoder = None
    pipe._vl_processor = None
    torch.cuda.empty_cache()

    def edit_image_tokens(x: Any, offset: Any, scl: Any, rep: Any) -> Any:
        """sae edit of the 96 image positions only (the sae is trained on image tokens); the 12 others pass through."""
        idx = lambda a: None if a is None else torch.as_tensor(a, device="cuda")  # noqa: E731
        out = x.clone()
        out[mask] = S.edit_tokens(sae, x[mask], offset[mask], idx(scl), FACTOR, idx(rep))
        return out

    def tokens_for(arm: str, style: str) -> Any:
        """Style tokens [108, 6144] of an image under an arm (fp32)."""
        st = states[style][None]
        if arm == "none":
            return ks.style_tokens(dit, st)[0]
        if arm.startswith("n_"):
            rep, scl = arm_sets(arm, sel)
            tr = lambda a: None if a is None else torch.as_tensor(a, device="cuda")  # noqa: E731
            with tin_h_edit(dit, mask, tr(rep), tr(scl), img_mean, rest_mean):
                return ks.style_tokens(dit, st)[0]
        base = ks.style_tokens(dit, st)[0]
        rep, scl = arm_sets(arm, sel)
        return edit_image_tokens(base, torch.zeros_like(base), scl, rep)

    def code_block(arm: str, code: int) -> Any:
        """Code block [108, 6144] under a sae arm (fp32)."""
        block = torch.from_numpy(ks.sref_from_code(default, code, SW_CODE).tokens).cuda()
        if arm == "none":
            return block
        rep, scl = arm_sets(arm, sel)
        return edit_image_tokens(block, block_mean, scl, rep)

    with torch.inference_mode():
        image_arms = ("none",) + NEURON_ARMS if NEURON_ONLY else ("none",) + NEURON_ARMS + SAE_ARMS
        image_tokens = {(arm, s): tokens_for(arm, s) for arm in image_arms for s in refs}
        code_blocks = {} if NEURON_ONLY else {(arm, c): code_block(arm, c) for arm in ("none",) + SAE_ARMS for c in CODES}
        # no-op and plain reconstruction, as sanity arms on the image path
        for s in ([] if NEURON_ONLY else refs):
            x = image_tokens[("none", s)]
            image_tokens[("s_noop", s)] = S.edit_tokens(sae, x, torch.zeros_like(x))
            z = sae.encode(x)
            image_tokens[("s_recon", s)] = sae.decode(z)
    if not NEURON_ONLY:
      sh.write(OUT / "token_checks.json", dict(
        noop_max_abs=max(float((image_tokens[("s_noop", s)] - image_tokens[("none", s)]).abs().max()) for s in refs),
        recon_rel_error=float(np.mean([float((image_tokens[("s_recon", s)] - image_tokens[("none", s)]).norm() /
                                              image_tokens[("none", s)].norm()) for s in refs]))))
    begin = time()
    for n, cell in enumerate(todo):
        embeds, m = (t.cuda() for t in text[cell["name"]])
        arms = ("none",) + NEURON_ARMS + SAE_ARMS if cell["kind"] == "image" else ("none",) + SAE_ARMS
        if NEURON_ONLY:
            arms = ("none",) + NEURON_ARMS
        if not NEURON_ONLY and cell["kind"] == "image" and cell["sw"] == 1.5 and cell["rep"] == 0 and cell["prompt"] == "lighthouse":
            arms += ("s_noop", "s_recon")
        for arm in arms:
            if (cell["name"], arm) in finished:
                continue
            tok = (image_tokens[(arm, cell["style"])] * cell["sw"] if cell["kind"] == "image" else code_blocks[(arm, cell["code"])])
            path = OUT / "renders" / arm / f"{cell['name']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.cuda.synchronize()
            t0 = time()
            image = ks.sample(pipe, embeds, m, cell["seed"], ks.StyleBlock(tok.float().cpu().numpy(), 0.0), sh.SIZE, sh.STEPS)
            torch.cuda.synchronize()
            image.save(path)
            records.append(cell | dict(arm=arm, path=str(path.relative_to(OUT)), latency_s=time() - t0))
        if n % 5 == 0:
            sh.write(OUT / "records.json", records)
            say(f"cell {n + 1}/{len(todo)} renders {len(records)} {time() - begin:.0f}s")
    sh.write(OUT / "records.json", records)
    say("render done")


def score() -> None:
    """fp32 judges over the rendered cells; per-arm tables for images (csd / dino to ref, clip-t) and codes (within-code)."""
    import torch
    from chameleon.judges import Judges

    records = json.loads((OUT / "records.json").read_text())
    by_name: dict[str, set[str]] = {}
    for r in records:
        by_name.setdefault(r["name"], set()).add(r["arm"])
    core = {"none", *NEURON_ARMS} if NEURON_ONLY else {"none", *NEURON_ARMS, *SAE_ARMS}
    complete = {n for n, a in by_name.items() if (core <= a) or ({"none", *SAE_ARMS} <= a and n.startswith("code"))}
    records = [r for r in records if r["name"] in complete]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges = Judges()
    images = [b.rgb(OUT / r["path"]) for r in records]
    emb = {j: judges.embed(j, images, bs=16) for j in ("csd", "dino")}
    clip, caps = judges.embed("clip", images, bs=16), judges.text([r["caption"] for r in records])
    refs = {c["style"]: b.rgb(CACHE / "inputs/refs12" / f"{c['style']}.png") for c in
            json.loads((CACHE / "inputs/inputs_audit/cases.json").read_text())["locked12"]}
    ref_emb = {j: dict(zip(refs, judges.embed(j, list(refs.values()), bs=16), strict=True)) for j in ("csd", "dino")}
    for i, r in enumerate(records):
        r["clip_t"] = float(clip[i] @ caps[i])
        if r["kind"] == "image":
            for j in ("csd", "dino"):
                r[j] = float(emb[j][i] @ ref_emb[j][r["style"]])
    base = {r["name"]: i for i, r in enumerate(records) if r["arm"] == "none"}
    for i, r in enumerate(records):
        for j in ("csd", "dino"):
            r[f"{j}_to_none"] = float(emb[j][i] @ emb[j][base[r["name"]]])
    arms = list(dict.fromkeys(r["arm"] for r in records))
    table: Row = {}
    for arm in arms:
        rs = [r for r in records if r["arm"] == arm]
        im = [r for r in rs if r["kind"] == "image"]
        cd = [r for r in rs if r["kind"] == "code"]
        row: Row = dict(latency_s=mean(r["latency_s"] for r in rs))
        if im:
            row["image"] = {k: mean(r[k] for r in im) for k in ("csd", "dino", "clip_t", "csd_to_none", "dino_to_none")} | dict(n=len(im))
            row["image_by_sw"] = {str(sw): {k: mean(r[k] for r in im if r["sw"] == sw) for k in ("csd", "dino", "clip_t")}
                                  for sw in (1.0, 1.5) if any(r["sw"] == sw for r in im)}
        if cd:
            groups: dict[tuple[int, int], list[int]] = {}
            for i, r in enumerate(records):
                if r["arm"] == arm and r["kind"] == "code":
                    groups.setdefault((r["code"], r["rep"]), []).append(i)
            per: dict[str, Row] = {}
            for (code, _), ids in groups.items():
                if len(ids) < 2:
                    continue
                off = ~np.eye(len(ids), dtype=bool)
                for j in ("csd", "dino"):
                    per.setdefault(str(code), dict(csd=[], dino=[]))[j].append(float((emb[j][ids] @ emb[j][ids].T).numpy()[off].mean()))
            row["code"] = dict(within_csd=mean(mean(v["csd"]) for v in per.values()), within_dino=mean(mean(v["dino"]) for v in per.values()),
                               clip_t=mean(r["clip_t"] for r in cd), n=len(cd),
                               per_code={c: dict(csd=mean(v["csd"]), dino=mean(v["dino"])) for c, v in per.items()})
        table[arm] = row
    sh.write(OUT / "summary.json", dict(arms=table, cells_complete=len(complete), records=len(records)))
    sh.write(OUT / "records_scored.json", records)
    for arm, row in table.items():
        say(f"{arm}: " + " ".join(f"{k} {v}" for k, v in (("image", {a: round(b_, 3) for a, b_ in row.get('image', {}).items()}),
                                                          ("code", {a: round(b_, 3) for a, b_ in row.get("code", {}).items() if a != 'per_code'}))))


def sheets() -> None:
    """Comparison sheets (columns = arms, rows = cells) for images (first 12 sw 1.5 locked cells) and codes."""
    from PIL import Image, ImageDraw, ImageFont

    records = json.loads((OUT / "records_scored.json").read_text())
    by = {(r["arm"], r["name"]): r for r in records}
    font = ImageFont.load_default(size=13)
    tile = 150

    def page(names: list[str], arms: list[str], file: str, title: str) -> None:
        sheet = Image.new("RGB", (24 + len(arms) * (tile + 6), 60 + len(names) * (tile + 22)), (246, 242, 234))
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), title, font=ImageFont.load_default(size=18), fill=(38, 34, 30))
        for k, a in enumerate(arms):
            draw.text((12 + k * (tile + 6), 36), a, font=font, fill=(38, 34, 30))
        for j, n in enumerate(names):
            for k, a in enumerate(arms):
                if (a, n) in by:
                    with Image.open(OUT / by[(a, n)]["path"]) as im:
                        sheet.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (12 + k * (tile + 6), 56 + j * (tile + 22)))
            draw.text((12, 56 + j * (tile + 22) + tile + 2), n[:90], font=font, fill=(112, 104, 94))
        sheet.save(OUT / file, quality=88, optimize=True)
        say(f"wrote {file} {sheet.size}")

    img = sorted({r["name"] for r in records if r["kind"] == "image" and r["sw"] == 1.5 and r["rep"] == 0 and r["prompt"] == "locked"})
    code = sorted({r["name"] for r in records if r["kind"] == "code" and r["rep"] == 0 and r["prompt"] == "lighthouse"})
    page(img, ["none", *NEURON_ARMS, *SAE_ARMS], "steer_images.jpg", "steering, image styles (sw 1.5, locked prompt, seed A)")
    page(code, ["none", *SAE_ARMS], "steer_codes.jpg", "steering, integer codes (sw 1.5, lighthouse, seed A)")


if __name__ == "__main__":
    {"render": render, "score": score, "sheets": sheets}[sys.argv[1]]()
