"""Krea-2-Turbo v6 (normal rank-32 style lora + latent adain): 5-judge locked-12 eval of both inference modes.

arms (every baseline is re-scored in this process with the same judges, tf32 off, so the table is one protocol):
  v6_adain_ref512        v6 lora, native two-way reference (512 px center-fit), TRIGGER + caption, 8 steps, fresh render
  v6_adain_sref_fisher   v6 lora + fisher --sref variant space fit with v6 attached (no reference tokens), plain caption
  v6_adain_sref_v5space  control: v6 lora + the v5-fit fisher space (isolates the lora from the space refit)
  v5_ref512 / v5_sref_fisher / base_sref_fisher   renders already on the hub, re-scored
  ostris                 the 12 bundled locked-12 renders of the ostris style-reference lora (a100), re-scored
judges: csd, oneig, dino_gram, dino leakage, clip-t (chameleon.judges) + latency_s. writes eval_summary.json, the
warm-paper sheet [reference | v6 native ref 512 | v6 --sref fisher], and pushes to krea2-style-lora/<run-prefix>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parent / "src"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.append(str(extra))

import krea2_turbo_lora_v5 as v5  # noqa: E402

V5_RUN = "v5_turbo"
JUDGE_KEYS = ("csd", "oneig", "dino_gram", "dino_leakage", "clip_t", "latency_s")
PAPER, INK, MUTED = (244, 239, 230), (43, 38, 33), (122, 112, 99)


def score_arm(judges: Any, rows: list[dict], refs: dict[str, Any], ims: list[Any]) -> list[dict]:
    """Five judges in fp32 with tf32 off, against the original reference and the bare caption."""
    import torch

    from krea2_eval_suite import score_multi

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        return score_multi(judges, rows, refs, ims)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def arm_means(rows: list[dict]) -> dict[str, Any]:
    """Mean of each judge and of the measured latency (None when the arm has no latency)."""
    out: dict[str, Any] = {}
    for k in JUDGE_KEYS:
        values = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(mean(values), 4) if len(values) == len(rows) else None
    return out | {"n": len(rows)}


def warm_sheet(columns: list[str], rows: list[list[Any]], tile: int = 300, gap: int = 14, head: int = 56) -> Any:
    """Warm-paper contact sheet: a title row of column names above equally sized tiles, no other labels."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    width = gap + len(columns) * (tile + gap)
    sheet = Image.new("RGB", (width, head + gap + len(rows) * (tile + gap)), PAPER)
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # pillow < 10.1 has a fixed small font only
        font = ImageFont.load_default()
    for x, name in enumerate(columns):
        left = gap + x * (tile + gap)
        box = draw.textbbox((0, 0), name, font=font)
        draw.text((left + (tile - (box[2] - box[0])) / 2, (head - (box[3] - box[1])) / 2), name, fill=INK, font=font)
    for y, row in enumerate(rows):
        for x, im in enumerate(row):
            fitted = ImageOps.fit(im.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(fitted, (gap + x * (tile + gap), head + gap + y * (tile + gap)))
    return sheet


def load_png_rows(folder: Path, cases: list[Any], latency: dict[str, float | None]) -> tuple[list[dict], list[Any]]:
    """Rows and images of an existing render folder named <case>.png."""
    rows, ims = [], []
    for c in cases:
        rows.append(dict(name=c.name, group=c.group, style=c.style, caption=c.caption, latency_s=latency.get(c.name)))
        ims.append(v5.rgb(folder / f"{c.name}.png"))
    return rows, ims


def run(args: argparse.Namespace) -> None:
    """Render the two v6 modes (plus control), re-score the baselines, write and push the receipts."""
    import numpy as np  # noqa: F401
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image, ImageOps

    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges

    v5.use_run(args.run_prefix, args.adapter_name)
    api, out = v5.hub_api(), Path(args.work) / "eval"
    if not args.force and v5.hub_has(api, v5.LORA_REPO, "model", f"{v5.LORA_DIR}/eval_summary.json"):
        v5.say("eval_summary.json already on the hub, skipping")
        return
    t0 = time.time()
    cfg = v5.Config()
    _, cases, _ = v5.load_inputs(cfg.pairs_per_style, cfg.seed)
    locked = [c for c in cases if c.group == "locked12"]
    pil = {c.name: v5.rgb(v5.hub_file(c.repo, c.file, c.rev)) for c in locked}
    refs = {c.style: pil[c.name] for c in locked}

    v5.tune_backends()
    turbo = v5.fetch_models(dit=True)
    pipe = ks.load_pipeline(str(turbo), processor=v5.processor_dir())
    ks.fast_patch_embed(pipe.text_encoder)
    adapter = v5.get_adapter(api, Path(args.work), None)
    wrapped = v5.attach_adapter(pipe, adapter, name="v6")
    pipe.transformer.enable_adapters()
    v5.say(f"v6 adapter attached to {wrapped} linears")
    cuda = torch.device("cuda")

    snap = Path(snapshot_download(v5.LORA_REPO, repo_type="model", allow_patterns=[
        f"{v5.LORA_DIR}/sref/space_fisher/*", f"{V5_RUN}/sref/space_fisher/*", f"{V5_RUN}/eval/records.json",
        f"{V5_RUN}/eval/renders/ref512/*", "eval_suite_v5_p2/renders/*", "eval_suite_v5_p2/summary.json"]))
    judges = Judges()
    arms: dict[str, list[dict]] = {}
    images: dict[str, list[Any]] = {}

    # --- v6 native reference, 512 px --------------------------------------------------------------------------
    with torch.inference_mode():
        text = {c.name: pipe.encode_prompt(v5.TRIGGER + c.caption, [v5.vl_view(pipe, pil[c.name])], 1, 512, cuda) for c in locked}

        def native(c: Any) -> Any:
            """One seeded 768 px render with the reference center-fit to 512 x 512."""
            ref = ImageOps.fit(pil[c.name], (512, 512), Image.Resampling.LANCZOS)
            embeds, mask = text[c.name]
            return pipe(prompt_embeds=embeds, prompt_embeds_mask=mask, image=ref, reference_max_pixels=512 * 512, kv_cache=False,
                        height=cfg.resolution, width=cfg.resolution, num_inference_steps=cfg.inference_steps,
                        guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(c.seed)).images[0]

        native(locked[0])  # warmup, discarded
        rows, ims = [], []
        for c in locked:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            image = native(c)
            torch.cuda.synchronize()
            rows.append(dict(name=c.name, group=c.group, style=c.style, caption=c.caption, seed=c.seed,
                             latency_s=time.perf_counter() - begin))
            ims.append(image)
        arms["v6_adain_ref512"], images["v6_adain_ref512"] = rows, ims
        v5.say(f"v6_adain_ref512 rendered, {arm_means(rows)['latency_s']} s mean")

    # --- v6 / sref arms -----------------------------------------------------------------------------------------
    with torch.inference_mode():
        plain = {c.name: pipe.encode_prompt(c.caption, None, 1, 512, cuda) for c in locked}

        def sref_arm(name: str, space_dir: Path) -> None:
            """Fisher variant space, image -> style block (search 0, sw 1) -> 8-step render on the plain caption."""
            space = ks.load_space(space_dir, "variant")
            first = locked[0]
            ks.sample(pipe, *plain[first.name], seed=first.seed, style=ks.sref_from_image(pipe, space, pil[first.name], sw=1.0, search=0).block,
                      size=cfg.resolution, steps=cfg.inference_steps)  # warmup, discarded
            rows, ims = [], []
            for c in locked:
                begin = time.perf_counter()
                res = ks.sref_from_image(pipe, space, pil[c.name], sw=1.0, search=0)
                image = ks.sample(pipe, *plain[c.name], seed=c.seed, style=res.block, size=cfg.resolution, steps=cfg.inference_steps)
                torch.cuda.synchronize()
                rows.append(dict(name=c.name, group=c.group, style=c.style, caption=c.caption, seed=c.seed,
                                 latency_s=time.perf_counter() - begin))
                ims.append(image)
            arms[name], images[name] = rows, ims
            v5.say(f"{name} rendered, {arm_means(rows)['latency_s']} s mean")

        sref_arm("v6_adain_sref_fisher", snap / v5.LORA_DIR / "sref" / "space_fisher")
        sref_arm("v6_adain_sref_v5space", snap / V5_RUN / "sref" / "space_fisher")

    for name in ("v6_adain_ref512", "v6_adain_sref_fisher", "v6_adain_sref_v5space"):
        arms[name] = score_arm(judges, arms[name], refs, images[name])
        v5.say(f"{name} {arm_means(arms[name])}")

    # --- baselines re-scored in this process ---------------------------------------------------------------------
    v5_records = {r["name"]: r["latency_s"] for r in json.loads((snap / V5_RUN / "eval/records.json").read_text())["ref512"]}
    suite = json.loads((snap / "eval_suite_v5_p2/summary.json").read_text())
    baselines = {
        "v5_ref512": (snap / V5_RUN / "eval/renders/ref512", v5_records),
        "v5_sref_fisher": (snap / "eval_suite_v5_p2/renders/v5_sref_fisher", {c.name: suite["v5_sref_fisher"]["locked12"]["latency_s"] for c in locked}),
        "base_sref_fisher": (snap / "eval_suite_v5_p2/renders/base_sref_fisher", {c.name: suite["base_sref_fisher"]["locked12"]["latency_s"] for c in locked}),
        "ostris": (Path(args.ostris_dir), {c.name: None for c in locked}),
    }
    for name, (folder, latency) in baselines.items():
        rows, ims = load_png_rows(folder, locked, latency)
        if name == "ostris":
            for r in rows:
                r["latency_s"] = json.loads((folder / f"{r['name']}.json").read_text())["latency_s"]
        arms[name], images[name] = score_arm(judges, rows, refs, ims), ims
        v5.say(f"{name} {arm_means(arms[name])}")

    # --- receipts -------------------------------------------------------------------------------------------------
    for name in ("v6_adain_ref512", "v6_adain_sref_fisher", "v6_adain_sref_v5space"):
        for r, im in zip(arms[name], images[name], strict=True):
            path = out / "renders" / name / f"{r['name']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path)
    summary = dict(
        status="complete", panel="locked12 (12 cases), judges csd / oneig / dino_gram / dino_leakage / clip_t, fp32 tf32 off",
        locked12={name: arm_means(rows) for name, rows in arms.items()},
        latency_notes=dict(v6=f"{torch.cuda.get_device_name(0)}, synchronized batch-one call (native: precomputed text, ref vae + 8 steps + decode; "
                           "sref: picture states + style block + 8 steps)", v5_ref512="h200 run of v5 eval_stage (hub records.json)",
                           v5_sref_fisher_and_base_sref_fisher="mean from eval_suite_v5_p2 summary.json (nebius h200)",
                           ostris="a100 re-render of runs/krea2_v4_on_turbo (not the same gpu)"),
        previous_scores=dict(v5_ref512=suite["v5_ref512"]["locked12"], v5_sref_fisher=suite["v5_sref_fisher"]["locked12"],
                             base_sref_fisher=suite["base_sref_fisher"]["locked12"]),
        v5_ostris_3_judge_constant=v5.OSTRIS["locked12"], sref_space=f"{v5.LORA_DIR}/sref/space_fisher (variant, fit with v6 attached)",
        wrapped_linears=wrapped, eval_wall_s=round(time.time() - t0, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    v5.write(out / "eval_summary.json", summary)
    v5.write(out / "eval_records.json", {k: v for k, v in arms.items()})
    v5.write(out / "eval_config.json", dict(
        base=v5.TURBO, base_revision=v5.TURBO_REV, adapter=f"{v5.LORA_DIR}/{v5.ADAPTER_FILE}", adapter_sha256=v5.digest(adapter),
        steps=cfg.inference_steps, guidance_scale=0.0, resolution=cfg.resolution, trigger=v5.TRIGGER,
        sref=dict(sw=1.0, search=0, space="variant"), gpu=torch.cuda.get_device_name(0), packages=v5.versions(),
        script_sha256=v5.digest(Path(__file__))))
    sheet = warm_sheet(["Reference", "v6 Native Ref 512", "v6 --sref Fisher"],
                       [[pil[c.name], images["v6_adain_ref512"][i], images["v6_adain_sref_fisher"][i]] for i, c in enumerate(locked)])
    sheet.save(out / "krea2_v6_adain_sheet.jpg", quality=92)
    files = {f"{v5.LORA_DIR}/{p.relative_to(out)}": p for p in sorted(out.rglob("*")) if p.is_file()}
    v5.commit(api, v5.LORA_REPO, "model", files, f"[{v5.LORA_DIR}] eval", strict=True)
    v5.say("eval done and pushed")


def main() -> None:
    """Parse the flags and run."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.environ.get("V5_WORK", "/workspace/v5"))
    ap.add_argument("--run-prefix", default="v6_turbo_adain")
    ap.add_argument("--adapter-name", default="krea2_turbo_lora_v6_adain.safetensors")
    ap.add_argument("--ostris-dir", default=str(HERE / "inputs/ostris_locked12"))
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
