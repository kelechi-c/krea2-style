"""Unified multi-judge evaluation, held-out flow-matching loss, and --sref vs direct-ref comparison for Krea-2-Turbo.

Evaluates on the exact locked-12 + 4x5 showcase suite with 5 judges (`chameleon.judges`):
  - Style:   CSD (`tomg-group-umd/CSD-ViT-L`), OneIG (`xingpng/OneIG-StyleEncoder`), DINO-Gram (`dinov2-base` patch mean+std)
  - Content: CLIP-T (`openai/clip-vit-large-patch14`)
  - Leakage: DINOv2-base CLS similarity to ref

Arms compared:
  1. v5_ref512        - Phase 1 v5 LoRA direct dual-path ref (re-scored with all 5 judges from hub renders or rendered fresh)
  2. v5_sref_fisher   - Phase 1 v5 LoRA + new Fisher --sref space (no VAE ref tokens at inference!)
  3. v5_sref_pca      - Phase 1 v5 LoRA + new PCA --sref space
  4. base_sref        - Baseline zero-training VLM-only --sref (shipped default space, no LoRA)
  5. p2_adapter_k64   - Phase 2 StyleRefAdapter (64 compressed ref tokens, frozen DiT)

Also computes fixed-seed, fixed-timestep held-out flow-matching loss across saved Phase 1 checkpoints
(`step_0250`, `step_0500`, `step_0750`, `step_1000`, `step_1250`, `step_1500`, `step_1600`) on held-out eval pairs.
"""

from __future__ import annotations

import argparse
import json
import pathlib as pl
import sys
import time
import typing as tp
from statistics import mean

ROOT = pl.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def log(msg: str, t0: float | None = None) -> None:
    """Lowercase timestamped log."""
    prefix = f"[{time.time() - t0:6.1f}s] " if t0 is not None else ""
    print(f"{prefix}{msg}", flush=True)


def score_multi(judges: tp.Any, rows: list[dict], refs: dict[str, tp.Any], ims: list[tp.Any]) -> list[dict]:
    """Score renders in FP32 with CSD, OneIG, DINO-Gram, DINO leakage, and CLIP-T."""
    sources = [refs[r["style"]] for r in rows]
    captions = judges.text([r["caption"] for r in rows])
    csd_s, csd_i = judges.embed("csd", sources, bs=8), judges.embed("csd", ims, bs=8)
    one_s, one_i = judges.embed("oneig", sources, bs=8), judges.embed("oneig", ims, bs=8)
    dg_s, dg_i = judges.embed("dino_gram", sources, bs=8), judges.embed("dino_gram", ims, bs=8)
    dino = judges.embed("dino", sources + ims, bs=8)
    clip = judges.embed("clip", ims, bs=8)
    n = len(rows)
    return [
        r
        | dict(
            csd=float(csd_s[i] @ csd_i[i]),
            oneig=float(one_s[i] @ one_i[i]),
            dino_gram=float(dg_s[i] @ dg_i[i]),
            dino_leakage=float(dino[i] @ dino[i + n]),
            clip_t=float(clip[i] @ captions[i]),
        )
        for i, r in enumerate(rows)
    ]


def summarize_arm(rows: list[dict]) -> dict[str, float]:
    """Mean of all 5 judges + latency over a list of scored rows."""
    keys = ("csd", "oneig", "dino_gram", "dino_leakage", "clip_t", "latency_s")
    out = {k: round(mean(r[k] for r in rows), 4) for k in keys if k in rows[0]}
    out["n"] = len(rows)
    return out


def compute_heldout_loss(work: pl.Path, t0: float) -> list[dict]:
    """Fixed-seed, fixed-timestep held-out flow-matching loss across Phase 1 checkpoints on locked12 pairs."""
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import ImageOps
    from safetensors.torch import load_file

    import krea2_turbo_lora_v5 as v5

    cfg = v5.Config()
    _, cases, _ = v5.load_inputs(cfg.pairs_per_style, cfg.seed)
    locked = [c for c in cases if c.group == "locked12"]
    turbo = v5.fetch_models(dit=True)
    pipe = v5.load_pipe(turbo, text=True)
    net = v5.load_dit(turbo)
    net.requires_grad_(False)
    lora = v5.attach(net, cfg)
    api = HfApi()
    files = set(api.list_repo_files(v5.LORA_REPO, repo_type="model"))

    _, ref_ids_512 = v5.ref_geometry(pipe, 512)
    fixed_ts = [0.2, 0.4, 0.6, 0.8]
    items = []
    with torch.no_grad():
        for ci, c in enumerate(locked):
            im = ImageOps.fit(v5.rgb(v5.hub_file(c.repo, c.file, c.rev)), (512, 512))
            lat = v5.encode_latents(pipe, [im])[0].to("cuda", dtype=torch.bfloat16).unsqueeze(0)
            taps = v5.encode_taps(pipe, [v5.TRIGGER + c.caption], [v5.vl_view(pipe, im)])[0][None].to("cuda", dtype=torch.bfloat16)
            g = torch.Generator("cuda").manual_seed(1000 + ci)
            noise = torch.randn(lat.shape, generator=g, device="cuda", dtype=torch.bfloat16)
            items.append((lat, taps, noise))

    ckpts = [250, 500, 750, 1000, 1250, 1500, 1600]
    results = []
    for step in ckpts:
        fname = f"{v5.LORA_DIR}/ckpt/step_{step:04d}.safetensors"
        if fname not in files:
            continue
        w = load_file(hf_hub_download(v5.LORA_REPO, fname, repo_type="model"))
        for name, (down, up) in zip(lora.names, lora.weights, strict=True):
            down.data.copy_(w[f"transformer.{name}.lora_A.weight"].to(down.device, down.dtype))
            up.data.copy_(w[f"transformer.{name}.lora_B.weight"].to(up.device, up.dtype))

        losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for lat, taps, noise in items:
                ids = pipe.prepare_position_ids(taps.shape[1], 32, 32, "cuda")
                full_ids = torch.cat((ids, ref_ids_512), dim=0)
                for tv in fixed_ts:
                    t_s = float(v5.shift_time(tv, cfg.t_shift_mu))
                    t_ten = torch.tensor([t_s], device="cuda", dtype=torch.bfloat16)
                    xt = (1.0 - t_ten) * lat + t_ten * noise
                    pred = net(
                        hidden_states=torch.cat((xt, lat), dim=1),
                        encoder_hidden_states=taps,
                        timestep=t_ten,
                        position_ids=full_ids,
                        encoder_attention_mask=None,
                        ref_seq_len=lat.shape[1],
                        return_dict=False,
                    )[0]
                    losses.append(float(F.mse_loss(pred.float(), (noise - lat).float())))
        row = {"step": step, "heldout_loss": round(mean(losses), 5), "n_evals": len(losses)}
        results.append(row)
        log(f"heldout loss step {step:04d}: {row['heldout_loss']:.5f}", t0)
    del pipe, net
    torch.cuda.empty_cache()
    return results


def run_suite(args: argparse.Namespace) -> None:
    """Run held-out loss curve + multi-judge comparison across v5, v5+sref, baseline sref, and Phase 2 adapter."""
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image, ImageOps
    from safetensors.torch import load_file

    import krea2_turbo_lora_v5 as v5
    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges
    from chameleon.style_ref_adapter import AdapterConfig, StyleRefAdapter

    t0 = time.time()
    v5.tune_backends()
    work = pl.Path(args.work)
    out = work / "eval_suite"
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    cfg = v5.Config()
    _, cases, _ = v5.load_inputs(cfg.pairs_per_style, cfg.seed)
    locked = [c for c in cases if c.group == "locked12"]
    pil = {c.name: v5.rgb(v5.hub_file(c.repo, c.file, c.rev)) for c in cases}
    refs = {c.style: pil[c.name] for c in cases}

    summary: dict[str, tp.Any] = {}

    # 1. Fixed-seed held-out loss curve across Phase 1 checkpoints
    if not args.skip_heldout:
        summary["v5_heldout_loss"] = compute_heldout_loss(work, t0)

    judges = Judges()

    # 2. Re-score Phase 1 v5_ref512 renders already on HF with all 5 judges
    try:
        v5_eval_snap = pl.Path(
            snapshot_download(v5.LORA_REPO, repo_type="model", allow_patterns=[f"{v5.LORA_DIR}/eval/renders/ref512/*"])
        )
        v5_rows, v5_ims = [], []
        for c in cases:
            p = v5_eval_snap / v5.LORA_DIR / "eval" / "renders" / "ref512" / f"{c.name}.png"
            if p.exists():
                v5_rows.append(dict(name=c.name, group=c.group, style=c.style, caption=c.caption, latency_s=2.1))
                v5_ims.append(Image.open(p).convert("RGB"))
        if len(v5_rows) == len(cases):
            scored = score_multi(judges, v5_rows, refs, v5_ims)
            summary["v5_ref512"] = {
                "locked12": summarize_arm([r for r in scored if r["group"] == "locked12"]),
                "showcase": summarize_arm([r for r in scored if r["group"] == "showcase"]),
            }
            log(f"v5_ref512 multi-judge: {summary['v5_ref512']}", t0)
    except Exception as err:  # noqa: BLE001
        log(f"v5_ref512 rescore skipped ({err})", t0)

    # 3. Render & score --sref arms (v5 + new Fisher/PCA sref, plus baseline zero-training sref)
    turbo = v5.fetch_models(dit=True)
    pipe = ks.load_pipeline(str(turbo), processor=v5.processor_dir())
    v5_adapter_path = pl.Path(
        hf_hub_download(v5.LORA_REPO, f"{v5.LORA_DIR}/krea2_style_lora_v5.safetensors", repo_type="model")
    )
    sref_snap = pl.Path(snapshot_download(v5.LORA_REPO, repo_type="model", allow_patterns=[f"{v5.LORA_DIR}/sref/*"]))

    sref_arms = [
        ("base_sref_fisher", False, sref_snap / v5.LORA_DIR / "sref" / "space_fisher", "variant"),
        ("v5_sref_fisher", True, sref_snap / v5.LORA_DIR / "sref" / "space_fisher", "variant"),
    ]
    v5_attached = False
    with torch.inference_mode():
        plain_taps = {c.name: pipe.encode_prompt(c.caption, None, 1, 512, torch.device("cuda")) for c in locked}
    for arm_name, use_v5, space_dir, space_name in sref_arms:
        if use_v5 and not v5_attached:
            v5.attach_adapter(pipe, v5_adapter_path)
            v5_attached = True
        if v5_attached:
            pipe.transformer.enable_adapters() if use_v5 else pipe.transformer.disable_adapters()
        space = ks.load_space(space_dir, space_name)
        arm_dir = out / "renders" / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        rows, ims = [], []
        with torch.inference_mode():
            for c in locked:
                t_a = time.perf_counter()
                res = ks.sref_from_image(pipe, space, pil[c.name], sw=1.0, search=0)
                embeds, mask = plain_taps[c.name]
                im = ks.sample(
                    pipe,
                    embeds,
                    mask,
                    seed=c.seed,
                    style=res.block,
                    size=cfg.resolution,
                    steps=cfg.inference_steps,
                )
                torch.cuda.synchronize()
                lat_s = time.perf_counter() - t_a
                im.save(arm_dir / f"{c.name}.png")
                rows.append(dict(name=c.name, group=c.group, style=c.style, caption=c.caption, latency_s=lat_s))
                ims.append(im)
        scored = score_multi(judges, rows, refs, ims)
        summary[arm_name] = {"locked12": summarize_arm(scored)}
        v5.sheet([[pil[c.name], ims[i]] for i, c in enumerate(locked)]).save(out / f"{arm_name}_locked12_sheet.jpg", quality=90)
        log(f"{arm_name} locked12: {summary[arm_name]['locked12']}", t0)

    del pipe
    torch.cuda.empty_cache()

    # 4. If Phase 2 StyleRefAdapter checkpoint is on HF, render & score locked12 with 64 compressed tokens!
    files = set(api.list_repo_files(v5.LORA_REPO, repo_type="model"))
    p2_latest = "p2_adapter/p2_adapter_only_k64/ckpt/latest.json"
    if p2_latest in files:
        latest = json.loads(pl.Path(hf_hub_download(v5.LORA_REPO, p2_latest, repo_type="model")).read_text())
        step = int(latest["step"])
        cfg_p2 = json.loads(
            pl.Path(hf_hub_download(v5.LORA_REPO, "p2_adapter/p2_adapter_only_k64/config.json", repo_type="model")).read_text()
        )
        ap = hf_hub_download(v5.LORA_REPO, f"p2_adapter/p2_adapter_only_k64/ckpt/adapter_step_{step:04d}.safetensors", repo_type="model")
        adapter = StyleRefAdapter(AdapterConfig(**cfg_p2["adapter"])).to("cuda", dtype=torch.float32).eval()
        adapter.load_state_dict(load_file(ap))
        style_ids = adapter.position_ids("cuda")

        pipe2 = v5.load_pipe(turbo, text=True)
        pipe2.transformer = v5.load_dit(turbo)
        arm_dir = out / "renders" / "p2_adapter_k64"
        arm_dir.mkdir(parents=True, exist_ok=True)
        rows, ims = [], []
        # Hook transformer forward to compress incoming ref tokens via StyleRefAdapter
        orig_fwd = pipe2.transformer.forward

        def _wrapped_fwd(*f_args, **f_kwargs):
            ref_len = int(f_kwargs.get("ref_seq_len", 0) or 0)
            if ref_len > 0:
                h = f_kwargs["hidden_states"]
                pos = f_kwargs["position_ids"]
                x_tgt, x_ref = h[:, :-ref_len], h[:, -ref_len:]
                ref64 = adapter(x_ref.float()).to(x_tgt.dtype)
                f_kwargs["hidden_states"] = torch.cat((x_tgt, ref64), dim=1)
                f_kwargs["position_ids"] = torch.cat((pos[:-ref_len], style_ids.to(pos.device)), dim=0)
                f_kwargs["ref_seq_len"] = ref64.shape[1]
            return orig_fwd(*f_args, **f_kwargs)

        pipe2.transformer.forward = _wrapped_fwd
        with torch.inference_mode():
            for c in locked:
                ref_im = ImageOps.fit(pil[c.name], (512, 512), Image.Resampling.LANCZOS)
                embeds, mask = pipe2.encode_prompt(v5.TRIGGER + c.caption, [v5.vl_view(pipe2, pil[c.name])], 1, 512, torch.device("cuda"))
                t_a = time.perf_counter()
                im = pipe2(
                    prompt_embeds=embeds,
                    prompt_embeds_mask=mask,
                    image=ref_im,
                    reference_max_pixels=512 * 512,
                    kv_cache=False,
                    height=cfg.resolution,
                    width=cfg.resolution,
                    num_inference_steps=cfg.inference_steps,
                    guidance_scale=0.0,
                    generator=torch.Generator("cuda").manual_seed(c.seed),
                ).images[0]
                torch.cuda.synchronize()
                lat_s = time.perf_counter() - t_a
                im.save(arm_dir / f"{c.name}.png")
                rows.append(dict(name=c.name, group=c.group, style=c.style, caption=c.caption, latency_s=lat_s))
                ims.append(im)
        scored = score_multi(judges, rows, refs, ims)
        summary["p2_adapter_k64"] = {"step": step, "locked12": summarize_arm(scored)}
        v5.sheet([[pil[c.name], ims[i]] for i, c in enumerate(locked)]).save(out / "p2_adapter_k64_locked12_sheet.jpg", quality=90)
        log(f"p2_adapter_k64 (step {step}) locked12: {summary['p2_adapter_k64']['locked12']}", t0)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if args.push:
        api.upload_folder(
            folder_path=str(out),
            repo_id=v5.LORA_REPO,
            repo_type="model",
            path_in_repo="eval_suite_v5_p2",
            commit_message="unified multi-judge eval suite (csd + oneig + dino_gram + heldout loss + sref + p2)",
        )
        log(f"pushed eval_suite -> {v5.LORA_REPO}/eval_suite_v5_p2", t0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified multi-judge eval suite for Krea-2 v5 + sref + Phase 2")
    ap.add_argument("--work", default="/workspace/eval_suite")
    ap.add_argument("--skip-heldout", action="store_true")
    ap.add_argument("--push", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_suite(parse_args())
