"""chameleon-k2 --sref gate test: do style tokens that act late (steps) or only in the upper blocks (blocks) copy less?

four arms on the same cases and seeds, sw 1.5, guidance 0, 768 px, 8 steps, krea-2-turbo + ostris lora:
  baseline   style tokens at every step, attended in every block (the shipped path)
  blocks     style tokens attended only in blocks 10-27 (their keys are masked in blocks 0-9)
  steps      no style tokens in steps 0-1 (sketch), present in steps 2-7 (paint)
  both       both gates

cases: 7 integer codes (the showcase's six plus 271828) x the 4 v2 prompts, and 4 locked image styles x 2 prompts.

  run          pod: encode, render 4 x 36 images, score (fp32 judges), write summary.json
  sheets <dir> local: one warm-paper sheet per code group and one for the image styles
"""
from __future__ import annotations

import gc
import json
import sys
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import mean
from time import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import colab_krea2_sref_build as b  # noqa: E402
import colab_krea2_sref_showcase as sh  # noqa: E402

IN, OUT = Path("/content/inputs_gate"), Path("/content/out/gate")
SW = 1.5
ARMS = {"baseline": (0, 0), "blocks": (0, 10), "steps": (2, 0), "both": (2, 10)}  # (first_step, first_block)
CODES = tuple(c for c, _ in sh.CODES) + (271828,)
STYLES = b.PROBE  # four locked image styles (s10, s04, s17, s25)
Row = dict[str, Any]


def cases(locked: list[Row]) -> list[Row]:
    """The 28 code cases and 8 image cases; seeds follow the prompt (codes, as in v2) or the locked case."""
    out = [dict(name=f"{c}__{k}", code=c, prompt=k, caption=p, seed=s, kind="code")
           for c in CODES for k, (p, s) in b.PROMPTS.items()]
    by_name = {c["style"]: c for c in locked}
    for style in STYLES:
        c = by_name[style]
        extra, seed = b.PROMPTS["lighthouse"]
        out += [dict(name=f"{style}__locked", style=style, prompt="locked", caption=c["caption"], seed=c["seed"],
                     kind="image"),
                dict(name=f"{style}__lighthouse", style=style, prompt="lighthouse", caption=extra, seed=seed,
                     kind="image")]
    return out


def pair_means(sims: Any, rows: list[Row], keep: Any) -> float:
    """Mean similarity over the row pairs that satisfy keep(row_i, row_j)."""
    chosen = [(i, j) for i, j in combinations(range(len(rows)), 2) if keep(rows[i], rows[j])]
    return float(mean(float(sims[i, j]) for i, j in chosen))


def arm_metrics(rows: list[Row], emb: dict[str, Any], ref: dict[str, Any], base: dict[str, int]) -> Row:
    """One arm's table. rows carry emb row index in `at`. csd / dino rows are l2-normalised fp32."""
    codes = [r for r in rows if r["kind"] == "code"]
    images = [r for r in rows if r["kind"] == "image"]
    sims = {j: emb[j][[r["at"] for r in codes]] @ emb[j][[r["at"] for r in codes]].T for j in ("csd", "dino")}
    out: Row = dict(n=len(rows), clip_t=mean(r["clip_t"] for r in rows), latency_s=mean(r["latency_s"] for r in rows))
    per_code = {}
    for c in sorted({r["code"] for r in codes}):
        same = lambda x, y, c=c: x["code"] == c and y["code"] == c  # noqa: E731
        per_code[str(c)] = dict(**{f"within_{j}": pair_means(sims[j], codes, same) for j in sims},
                                clip_t=mean(r["clip_t"] for r in codes if r["code"] == c))
    out["codes"] = dict(
        within_csd=mean(v["within_csd"] for v in per_code.values()),
        within_dino=mean(v["within_dino"] for v in per_code.values()),
        between_csd=pair_means(sims["csd"], codes, lambda x, y: x["code"] != y["code"] and x["prompt"] != y["prompt"]),
        between_dino=pair_means(sims["dino"], codes, lambda x, y: x["code"] != y["code"] and x["prompt"] != y["prompt"]),
        clip_t=mean(r["clip_t"] for r in codes), per_code=per_code)
    per_style = {}
    for s in sorted({r["style"] for r in images}):
        mine = [r for r in images if r["style"] == s]
        per_style[s] = dict(csd=mean(r["csd"] for r in mine), dino=mean(r["dino"] for r in mine),
                            clip_t=mean(r["clip_t"] for r in mine),
                            within_csd=float(emb["csd"][mine[0]["at"]] @ emb["csd"][mine[1]["at"]]),
                            within_dino=float(emb["dino"][mine[0]["at"]] @ emb["dino"][mine[1]["at"]]))
    out["images"] = dict(**{k: mean(v[k] for v in per_style.values())
                            for k in ("csd", "dino", "clip_t", "within_csd", "within_dino")}, per_style=per_style)
    out["to_baseline"] = {j: mean(float(emb[j][r["at"]] @ emb[j][base[r["name"]]]) for r in rows)
                          for j in ("csd", "dino")}
    return out


def run() -> None:
    """Encode once, render the four arms, score in fp32."""
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    torch.backends.cuda.matmul.allow_tf32 = True
    cuda = torch.device("cuda")
    locked = json.loads((IN / "cases.json").read_text())["locked12"]
    spec = cases(locked)
    if len(spec) != 36 or len({r["name"] for r in spec}) != 36:
        raise RuntimeError("bad case set")
    turbo = str(sh.snapshot("krea/Krea-2-Turbo", sh.TURBO_REV))
    processor = str(sh.snapshot("Qwen/Qwen3-VL-4B-Instruct", sh.PROCESSOR_REV))
    lora = "/content/inputs/adapters/krea2_style_reference.safetensors"
    variant, default = ks.load_space(sh.SPACE, "variant"), ks.load_space(sh.SPACE, "default")
    gpu = torch.cuda.get_device_properties(0)
    config: Row = dict(
        platform="runpod", gpu=gpu.name, total_gib=gpu.total_memory / 2**30, model="krea/Krea-2-Turbo",
        model_revision=sh.TURBO_REV, raw_revision_encoder_vae=sh.RAW_REV, ostris_revision=sh.OSTRIS_REV,
        processor_revision=sh.PROCESSOR_REV, dtype="bf16", stats_dtype="fp32, tf32 off in the judges",
        resolution=sh.SIZE, steps=sh.STEPS, guidance_scale=0.0, sw=SW, arms=ARMS, codes=CODES, styles=STYLES,
        prompts=b.PROMPTS, cases=spec,
        spaces_sha256={n: sha256(ks.space_path(sh.SPACE, n).read_bytes()).hexdigest()
                       for n in (ks.SPACE_FILE, ks.IMAGE_FILE, ks.DEFAULT_FILE)},
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        module_sha256=sha256(Path(ks.__file__).read_bytes()).hexdigest(),
        packages={n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "accelerate", "numpy")},
        judges="chameleon.judges csd / dinov2-base / clip vit-l-14",
        expectation="gating blocks 10-27 did not reduce copying in phase 0 or the v3 cfg diagnostic: a null is plausible")
    sh.write(OUT / "config.json", config)

    refs = {s: b.rgb(IN / "refs" / f"{s}.png") for s in STYLES}
    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    with torch.inference_mode():
        states = {s: ks.picture_states(pipe, im).cpu() for s, im in refs.items()}
        text = {r["name"]: tuple(t.cpu() for t in pipe.encode_prompt(r["caption"], None, 1, 512, cuda)) for r in spec}
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()
    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights(lora, adapter_name="ostris")
    dit.enable_adapters()
    if len(dit.transformer_blocks) != 28:
        raise RuntimeError(f"expected 28 blocks, got {len(dit.transformer_blocks)}")
    styles: dict[str, Any] = {}
    with torch.inference_mode():
        for s, state in states.items():
            tokens = ks.style_tokens(dit, state[None].to(cuda))[0].cpu().numpy()
            styles[s] = ks.sref_from_tokens(variant, tokens, SW, search=0).block
    for c in CODES:
        styles[str(c)] = ks.sref_from_code(default, c, SW)

    records: list[Row] = []
    for arm, (first_step, first_block) in ARMS.items():
        gate = ks.Gate(first_step, first_block)
        for r in spec:
            path = OUT / "renders" / arm / f"{r['name']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            embeds, mask = (t.to(cuda) for t in text[r["name"]])
            torch.cuda.synchronize()
            begin = time()
            image = ks.sample(pipe, embeds, mask, r["seed"], styles[r.get("style") or str(r["code"])], sh.SIZE,
                              sh.STEPS, gate)
            torch.cuda.synchronize()
            seconds = time() - begin
            image.save(path)
            records.append(r | dict(arm=arm, path=str(path.relative_to(OUT)), latency_s=seconds))
            sh.say(f"render {arm} {r['name']} {seconds:.1f}s")
        sh.write(OUT / "records.json", records)
    peak = torch.cuda.max_memory_allocated() / 2**30

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges = Judges()
    images = [b.rgb(OUT / r["path"]) for r in records]
    emb = {j: judges.embed(j, images, bs=8) for j in ("csd", "dino")}
    ref_emb = {j: dict(zip(STYLES, judges.embed(j, [refs[s] for s in STYLES], bs=8), strict=True))
               for j in ("csd", "dino")}
    clip, captions = judges.embed("clip", images, bs=8), judges.text([r["caption"] for r in records])
    for i, r in enumerate(records):
        r["at"] = i
        r["clip_t"] = float(clip[i] @ captions[i])
        if r["kind"] == "image":
            for j in ("csd", "dino"):
                r[j] = float(emb[j][i] @ ref_emb[j][r["style"]])
    base = {r["name"]: r["at"] for r in records if r["arm"] == "baseline"}
    table = {arm: arm_metrics([r for r in records if r["arm"] == arm], emb, ref_emb, base) for arm in ARMS}
    deltas = {arm: {k: {c: table[arm]["codes"]["per_code"][c][k] - table["baseline"]["codes"]["per_code"][c][k]
                        for c in table[arm]["codes"]["per_code"]} for k in ("within_csd", "within_dino")}
              for arm in ARMS if arm != "baseline"}
    summary: Row = dict(status="complete", sw=SW, arms=table, per_code_delta_vs_baseline=deltas, peak_allocated_gib=peak,
                        gpu=gpu.name, wall_s=time() - sh.START, renders=len(records))
    for r in records:
        r.pop("at")
    sh.write(OUT / "records.json", records)
    sh.write(OUT / "summary.json", summary)
    for arm, m in table.items():
        sh.say(f"{arm}: codes within csd {m['codes']['within_csd']:.3f} dino {m['codes']['within_dino']:.3f} "
               f"clip {m['clip_t']:.3f} | images csd {m['images']['csd']:.3f} dino {m['images']['dino']:.3f}")
    sh.say("done all")


# ---- sheets --------------------------------------------------------------------------------------------------------

PAPER, INK, MUTED = sh.PAPER, sh.INK, sh.MUTED
TILE, MARGIN, GUTTER = 300, 48, 20


def sheets(folder: Path) -> None:
    """Warm-paper comparison sheets: columns are the four arms, rows are (code or style, prompt)."""
    from PIL import Image, ImageDraw, ImageFont

    records = json.loads((folder / "records.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    by = {(r["arm"], r["name"]): r for r in records}
    names = list(dict.fromkeys(r["name"] for r in records))

    def font(size: int, bold: bool = False) -> Any:
        weight = "Bold" if bold else "Regular"
        return ImageFont.truetype(str(Path.home() / f".local/share/fonts/sf/SF-Pro-Display-{weight}.otf"), size)

    def fit(text: str, face: Any, width: int) -> str:
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        while draw.textlength(text, font=face) > width and len(text) > 4:
            text = text[:-4] + "..."
        return text

    def page(rows: list[str], title: str, note: str, lead: bool, file: str) -> None:
        columns = len(ARMS) + int(lead)
        width = 2 * MARGIN + columns * TILE + (columns - 1) * GUTTER
        top = MARGIN + 100
        row_h = TILE + 44
        sheet = Image.new("RGB", (width, top + 40 + len(rows) * (row_h + GUTTER) + MARGIN), PAPER)
        draw = ImageDraw.Draw(sheet)
        draw.text((MARGIN, MARGIN), title, font=font(34, True), fill=INK)
        draw.text((MARGIN, MARGIN + 48), fit(note, font(18), width - 2 * MARGIN), font=font(18), fill=MUTED)
        for k, arm in enumerate(ARMS):
            x = MARGIN + (k + int(lead)) * (TILE + GUTTER)
            m = summary["arms"][arm]
            draw.text((x, top - 6), f"{arm}", font=font(24, True), fill=INK)
            draw.text((x, top + 22), f"within dino {m['codes']['within_dino']:.3f} | csd {m['codes']['within_csd']:.3f}"
                      if not lead else f"to ref csd {m['images']['csd']:.2f} | dino {m['images']['dino']:.2f}",
                      font=font(16), fill=MUTED)
        for j, name in enumerate(rows):
            y = top + 60 + j * (row_h + GUTTER)
            for k, arm in enumerate(ARMS):
                with Image.open(folder / by[(arm, name)]["path"]) as im:
                    tile = im.convert("RGB").resize((TILE, TILE), Image.Resampling.LANCZOS)
                sheet.paste(tile, (MARGIN + (k + int(lead)) * (TILE + GUTTER), y))
            r = by[("baseline", name)]
            label = f"{r.get('code') or r['style']}  {r['prompt']}"
            draw.text((MARGIN, y + TILE + 8), fit(label, font(18, True), TILE * 2), font=font(18, True), fill=INK)
            if lead:
                with Image.open(folder / "refs" / f"{r['style']}.png") as im:
                    ref = im.convert("RGB").resize((TILE, TILE), Image.Resampling.LANCZOS)
                sheet.paste(ref, (MARGIN, y))
        sheet.save(folder / file, quality=92, optimize=True)
        print(f"wrote {folder / file} {sheet.size}")

    code_names = [n for n in names if "__" in n and n.split("__")[0].isdigit()]
    codes = list(dict.fromkeys(n.split("__")[0] for n in code_names))
    note = ("sw 1.5, Krea-2-Turbo + Ostris LoRA, 768 px, 8 steps, same seed per row. blocks = style keys masked in "
            "blocks 0-9; steps = no style tokens in steps 0-1. Column numbers: mean within-code similarity.")
    for p, group in enumerate((codes[:4], codes[4:])):
        page([n for n in code_names if n.split("__")[0] in group], f"Gate test, integer codes {p + 1} of 2", note,
             False, f"gate_codes_{p + 1}.jpg")
    page([n for n in names if n.split("__")[0] in STYLES], "Gate test, image styles",
         note.replace("Column numbers: mean within-code similarity", "Column numbers: mean CSD / DINO to the reference"),
         True, "gate_images.jpg")


if __name__ == "__main__":
    if sys.argv[1] == "sheets":
        sheets(Path(sys.argv[2]))
    else:
        run()
