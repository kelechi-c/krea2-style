"""Krea-2 v7 (normal rank-32 style lora trained on the undistilled raw dit + latent adain): 5-judge locked-12 eval.

arms (every baseline is re-scored in this process with the same judges, tf32 off, so the table is one protocol):
  v7_raw_on_turbo_ref512       v7 lora zero-shot on krea-2-turbo, native two-way reference (512 px), 8 steps, guidance 0
  v7_raw_on_turbo_sref_fisher  v7 lora on turbo + fisher --sref variant space fit with v7 attached (no reference tokens)
  v7_raw_28step_ref512         v7 lora on native krea-2-raw, reference 512 px, 28 steps, cfg 3.5 (v4's "ostris cfg":
                               negative = trigger + the same reference with an empty caption), raw's dynamic time shift
  v5_ref512 / v6_adain_ref512 / v5_sref_fisher / v6_adain_sref_fisher / base_sref_fisher / ostris   renders on the hub (or
                               bundled), re-scored
judges: csd, oneig, dino_gram, dino leakage, clip-t (chameleon.judges) + latency_s. writes eval_summary.json, per-style
renders (`styles/<style>/{ref,turbo_ref512,raw_28step,turbo_sref}.png` + `strip.jpg`), the warm-paper sheet
[reference | v7 on turbo (8-step) | v7 on raw (28-step) | v7 turbo --sref], and pushes to krea2-style-lora/<run-prefix>/.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parent / "src"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.append(str(extra))

import krea2_turbo_lora_v5 as v5  # noqa: E402
from krea2_v6_adain_eval import arm_means, load_png_rows, score_arm, warm_sheet  # noqa: E402

V5_RUN, V6_RUN = "v5_turbo", "v6_turbo_adain"
RAW_STEPS, RAW_CFG = 28, 3.5  # v4's raw eval setting (G_OSTRIS); the vendored pipeline's own default would be 4.5
TURBO_ARMS = ("v7_raw_on_turbo_ref512", "v7_raw_on_turbo_sref_fisher")
RAW_ARM = "v7_raw_28step_ref512"
COLUMNS = ["Reference", "v7 on Turbo (8-step)", "v7 on Raw (28-step)", "v7 Turbo --sref"]
FILES = ("ref", "turbo_ref512", "raw_28step", "turbo_sref")


def load_raw_pipeline(root: Path, processor: str) -> Any:
    """The vendored pipeline loaded from the undistilled raw snapshot (not distilled: mu follows the token count)."""
    import torch
    from ostris_krea2_edit_pipeline import Krea2OstrisEditPipeline, Krea2Transformer2DModel
    from transformers import AutoProcessor

    from chameleon.krea2_sref import fast_patch_embed

    pipe = Krea2OstrisEditPipeline.from_pretrained(str(root), transformer=None, torch_dtype=torch.bfloat16)
    if pipe.config.is_distilled or tuple(pipe.text_encoder_select_layers) != v5.TAPS:
        raise RuntimeError("expected the undistilled raw pipeline with the v4 text taps")
    pipe._vl_processor = AutoProcessor.from_pretrained(processor)
    pipe.text_encoder.requires_grad_(False).eval().to("cuda")
    fast_patch_embed(pipe.text_encoder)
    pipe.vae.requires_grad_(False).eval().to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer = Krea2Transformer2DModel.from_pretrained(
        str(root), subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval().requires_grad_(False)
    return pipe


def render_turbo_arms(args: argparse.Namespace, api: Any, locked: list[Any], pil: dict[str, Any], snap: Path, cfg: Any,
                      arms: dict[str, list[dict]], images: dict[str, list[Any]]) -> tuple[Path, int]:
    """The two turbo arms with the v7 adapter attached; frees the pipeline afterwards."""
    import torch
    from PIL import Image, ImageOps

    from chameleon import krea2_sref as ks

    turbo = v5.fetch_models(dit=True)
    pipe = ks.load_pipeline(str(turbo), processor=v5.processor_dir())
    ks.fast_patch_embed(pipe.text_encoder)
    adapter = v5.get_adapter(api, Path(args.work), None)
    wrapped = v5.attach_adapter(pipe, adapter, name="v7")
    pipe.transformer.enable_adapters()
    v5.say(f"v7 adapter attached to {wrapped} turbo linears")
    cuda = torch.device("cuda")
    with torch.inference_mode():
        text = {c.name: pipe.encode_prompt(v5.TRIGGER + c.caption, [v5.vl_view(pipe, pil[c.name])], 1, 512, cuda) for c in locked}

        def native(c: Any) -> Any:
            """One seeded 768 px 8-step render with the reference center-fit to 512 x 512."""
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
        arms[TURBO_ARMS[0]], images[TURBO_ARMS[0]] = rows, ims
        v5.say(f"{TURBO_ARMS[0]} rendered, {arm_means(rows)['latency_s']} s mean")

        plain = {c.name: pipe.encode_prompt(c.caption, None, 1, 512, cuda) for c in locked}
        space = ks.load_space(snap / v5.LORA_DIR / "sref" / "space_fisher", "variant")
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
        arms[TURBO_ARMS[1]], images[TURBO_ARMS[1]] = rows, ims
        v5.say(f"{TURBO_ARMS[1]} rendered, {arm_means(rows)['latency_s']} s mean")
    del pipe, text, plain, space
    gc.collect()
    torch.cuda.empty_cache()
    return adapter, wrapped


def render_raw_arm(adapter: Path, locked: list[Any], pil: dict[str, Any], arms: dict[str, list[dict]],
                   images: dict[str, list[Any]], cfg: Any) -> int:
    """v7 on the native undistilled raw dit: 28 steps, cfg 3.5, negative = trigger + the same reference, dynamic shift."""
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image, ImageOps

    root = Path(snapshot_download(v5.RAW, revision=v5.RAW_REV, allow_patterns=[
        "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "vae/*", "transformer/*"]))
    pipe = load_raw_pipeline(root, v5.processor_dir())
    wrapped = v5.attach_adapter(pipe, adapter, name="v7")
    pipe.transformer.enable_adapters()
    v5.say(f"v7 adapter attached to {wrapped} raw linears; distilled={pipe.config.is_distilled}")
    cuda = torch.device("cuda")
    with torch.inference_mode():
        views = {c.name: [v5.vl_view(pipe, pil[c.name])] for c in locked}
        text = {c.name: pipe.encode_prompt(v5.TRIGGER + c.caption, views[c.name], 1, 512, cuda) for c in locked}
        negative = {c.name: pipe.encode_prompt(v5.TRIGGER, views[c.name], 1, 512, cuda) for c in locked}

        def native(c: Any) -> Any:
            """One seeded 768 px 28-step cfg render with the reference center-fit to 512 x 512."""
            ref = ImageOps.fit(pil[c.name], (512, 512), Image.Resampling.LANCZOS)
            (embeds, mask), (neg, neg_mask) = text[c.name], negative[c.name]
            return pipe(prompt_embeds=embeds, prompt_embeds_mask=mask, negative_prompt_embeds=neg, negative_prompt_embeds_mask=neg_mask,
                        image=ref, reference_max_pixels=512 * 512, kv_cache=False, height=cfg.resolution, width=cfg.resolution,
                        num_inference_steps=RAW_STEPS, guidance_scale=RAW_CFG,
                        generator=torch.Generator("cuda").manual_seed(c.seed)).images[0]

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
    arms[RAW_ARM], images[RAW_ARM] = rows, ims
    v5.say(f"{RAW_ARM} rendered, {arm_means(rows)['latency_s']} s mean")
    del pipe, text, negative
    gc.collect()
    torch.cuda.empty_cache()
    return wrapped


def save_renders(out: Path, locked: list[Any], pil: dict[str, Any], arms: dict[str, list[dict]], images: dict[str, list[Any]]) -> None:
    """Arm folders `renders/<arm>/<case>.png` plus, per style, the four individual pngs and the 4-panel strip."""
    for name in (*TURBO_ARMS, RAW_ARM):
        for r, im in zip(arms[name], images[name], strict=True):
            path = out / "renders" / name / f"{r['name']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path)
    for i, c in enumerate(locked):
        tiles = [pil[c.name], images[TURBO_ARMS[0]][i], images[RAW_ARM][i], images[TURBO_ARMS[1]][i]]
        folder = out / "styles" / c.style
        folder.mkdir(parents=True, exist_ok=True)
        for tile, name in zip(tiles, FILES, strict=True):
            tile.convert("RGB").save(folder / f"{name}.png")
        warm_sheet(COLUMNS, [tiles], tile=384, head=48).save(folder / "strip.jpg", quality=92)


def run(args: argparse.Namespace) -> None:
    """Render the three v7 arms, re-score the baselines, write and push the receipts."""
    import torch
    from huggingface_hub import snapshot_download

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
    snap = Path(snapshot_download(v5.LORA_REPO, repo_type="model", allow_patterns=[
        f"{v5.LORA_DIR}/sref/space_fisher/*", f"{V5_RUN}/eval/records.json", f"{V5_RUN}/eval/renders/ref512/*",
        f"{V6_RUN}/eval_records.json", f"{V6_RUN}/renders/*", "eval_suite_v5_p2/renders/*", "eval_suite_v5_p2/summary.json"]))
    judges = Judges()
    arms: dict[str, list[dict]] = {}
    images: dict[str, list[Any]] = {}
    adapter, wrapped = render_turbo_arms(args, api, locked, pil, snap, cfg, arms, images)
    wrapped_raw = render_raw_arm(adapter, locked, pil, arms, images, cfg)
    for name in (*TURBO_ARMS, RAW_ARM):
        arms[name] = score_arm(judges, arms[name], refs, images[name])
        v5.say(f"{name} {arm_means(arms[name])}")

    # --- baselines re-scored in this process ---------------------------------------------------------------------
    v5_records = {r["name"]: r["latency_s"] for r in json.loads((snap / V5_RUN / "eval/records.json").read_text())["ref512"]}
    v6_records = json.loads((snap / V6_RUN / "eval_records.json").read_text())
    v6_latency = {k: {r["name"]: r["latency_s"] for r in v6_records[k]} for k in ("v6_adain_ref512", "v6_adain_sref_fisher")}
    suite = json.loads((snap / "eval_suite_v5_p2/summary.json").read_text())
    baselines = {
        "v5_ref512": (snap / V5_RUN / "eval/renders/ref512", v5_records),
        "v6_adain_ref512": (snap / V6_RUN / "renders/v6_adain_ref512", v6_latency["v6_adain_ref512"]),
        "v5_sref_fisher": (snap / "eval_suite_v5_p2/renders/v5_sref_fisher", {c.name: suite["v5_sref_fisher"]["locked12"]["latency_s"] for c in locked}),
        "v6_adain_sref_fisher": (snap / V6_RUN / "renders/v6_adain_sref_fisher", v6_latency["v6_adain_sref_fisher"]),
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
    save_renders(out, locked, pil, arms, images)
    qwen = json.loads((HERE / "inputs/qwen_image21_locked12.json").read_text())
    summary = dict(
        status="complete", panel="locked12 (12 cases), judges csd / oneig / dino_gram / dino_leakage / clip_t, fp32 tf32 off",
        locked12={name: arm_means(rows) for name, rows in arms.items()},
        latency_notes=dict(v7=f"{torch.cuda.get_device_name(0)}, synchronized batch-one call (native: precomputed text, ref vae + denoise + decode; "
                           "sref: picture states + style block + 8 steps); raw arm = 28 steps x (cond + uncond)",
                           v5_ref512="h200 run of v5 eval_stage (hub records.json)", v6="h200 v6 eval (hub eval_records.json)",
                           v5_sref_fisher_and_base_sref_fisher="mean from eval_suite_v5_p2 summary.json (nebius h200)",
                           ostris="a100 re-render of runs/krea2_v4_on_turbo (not the same gpu)"),
        raw_arm=dict(steps=RAW_STEPS, guidance_scale=RAW_CFG, negative="trigger + same 512 px reference, empty caption (v4 ostris cfg)",
                     time_shift="dynamic, calculate_shift(48 x 48 tokens) = 0.7167", resolution=cfg.resolution),
        qwen_image21_cross_run=dict(source="runs/qwen_image21_lora_v1/eval_summary.json (undistilled Qwen-Image-2.1 rank-32 lora + adain 0.08; "
                                    "different base model and GPU run, same locked12 cases and judges, not re-scored here)", **qwen),
        sref_space=f"{v5.LORA_DIR}/sref/space_fisher (variant, fit with the v7 lora attached on turbo)",
        wrapped_linears=dict(turbo=wrapped, raw=wrapped_raw), eval_wall_s=round(time.time() - t0, 1),
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    v5.write(out / "eval_summary.json", summary)
    v5.write(out / "eval_records.json", {k: v for k, v in arms.items()})
    v5.write(out / "eval_config.json", dict(
        train_base=v5.RAW, train_base_revision=v5.RAW_REV, turbo=v5.TURBO, turbo_revision=v5.TURBO_REV,
        adapter=f"{v5.LORA_DIR}/{v5.ADAPTER_FILE}", adapter_sha256=v5.digest(adapter), turbo_steps=cfg.inference_steps,
        turbo_guidance_scale=0.0, raw_steps=RAW_STEPS, raw_guidance_scale=RAW_CFG, resolution=cfg.resolution, trigger=v5.TRIGGER,
        sref=dict(sw=1.0, search=0, space="variant"), gpu=torch.cuda.get_device_name(0), packages=v5.versions(),
        script_sha256=v5.digest(Path(__file__))))
    warm_sheet(COLUMNS, [[pil[c.name], images[TURBO_ARMS[0]][i], images[RAW_ARM][i], images[TURBO_ARMS[1]][i]]
                         for i, c in enumerate(locked)]).save(out / "krea2_v7_raw_adain_sheet.jpg", quality=92)
    files = {f"{v5.LORA_DIR}/{p.relative_to(out)}": p for p in sorted(out.rglob("*")) if p.is_file()}
    v5.commit(api, v5.LORA_REPO, "model", files, f"[{v5.LORA_DIR}] eval", strict=True)
    v5.say("eval done and pushed")


def main() -> None:
    """Parse the flags and run."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.environ.get("V5_WORK", "/workspace/v7"))
    ap.add_argument("--run-prefix", default="v7_raw_adain")
    ap.add_argument("--adapter-name", default="krea2_raw_lora_v7_adain.safetensors")
    ap.add_argument("--ostris-dir", default=str(HERE / "inputs/ostris_locked12"))
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
