"""Modal eval of krea-2 v8 raw (final and middle checkpoint) against v7 on the undistilled krea-2-raw.

render settings are v7's raw arm (scripts/krea2_v7_raw_eval.py): 28 steps, true cfg 3.5, negative = trigger + the same
reference with an empty caption, 512 px center-fit reference, 768 px, raw's dynamic time shift. cases: locked12 (dataset
captions and seeds; v7's renders are reused from the hub) and the 13 new handpicked styles with the two prompts of
the qwen v5 showcase at seed 1234. five judges (csd, oneig, dino_gram, dino leakage, clip-t) in fp32.

every render is committed to the modal volume as it is made and each arm is pushed to the private repo, so a rerun skips
what exists. estimate, from v7's 13.1 s per render on an h200 taken as 20-28 s on an l40s at ~$2.4 / h: 102 renders,
40-58 min, $1.6-2.3 (--skip-v7: 76 renders, $1.3-1.8). hard ceiling GPU_MAX_S = 90 min, ~$3.6. gpu path not yet run.

    modal run scripts/modal_krea2_v8_eval.py            # stage weights on cpu, then render + score on one l40s
    modal run scripts/modal_krea2_v8_eval.py --skip-v7
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

HERE = Path(__file__).resolve().parent
REMOTE = Path("/opt/v8eval")
ROOT = HERE.parent if modal.is_local() else REMOTE
RUN, OUT_REPO = "krea2_v8_raw", "tensorkelechi/chameleon-private-eval"
V7_REPO, V7_RUN = "tensorkelechi/krea2-style-lora", "v7_raw_adain"
V7_ADAPTER = f"{V7_RUN}/krea2_raw_lora_v7_adain.safetensors"
STEPS, CFG, RES, REF_PX, SEED = 28, 3.5, 768, 512, 1234
GPU_MAX_S = 5400
REFS = "runs/qwen_v5/showcase/inputs/refs"
LOCAL_CODE = ("scripts/krea2_turbo_lora_v5.py", "scripts/krea2_v7_raw_eval.py", "scripts/krea2_v6_adain_eval.py",
              "scripts/krea2_eval_suite.py", "src/chameleon/judges.py",
              "src/chameleon/krea2_sref.py", "runs/krea2_textenc/upstream/ostris_krea2_edit_pipeline.py")

# the 13 new handpicked styles and their two content prompts, copied from scripts/qwen_v5_showcase.py
PROMPTS: tuple[tuple[str, str, str], ...] = (
    ("h01",
     "A herd of elephants walking across a savanna toward a watering hole, acacia trees on the horizon",
     "A steam train crossing a stone bridge over a canyon"),
    ("h02",
     "A small red seaplane floating beside a wooden pier on a calm bay",
     "A bowl of ramen with chopsticks, a glass of iced tea and a folded newspaper on a cafe table"),
    ("h03",
     "An astronaut floating beside a satellite above the Earth",
     "A cat sleeping on a stack of books next to a potted plant by a window"),
    ("h09",
     "A gothic cathedral facade with two towers and a round rose window",
     "A hummingbird hovering at a hibiscus flower"),
    ("h11",
     "A wolf howling on a snowy ridge under a full moon",
     "A ruined castle on a hill above a lake"),
    ("h13",
     "Kids jumping rope in a schoolyard, two holding the rope, one jumping, others waiting in line",
     "A red sports car parked in front of a gas station"),
    ("k087",
     "A heron standing in shallow water among reeds",
     "A mountain range with clouds drifting between the peaks"),
    ("k207",
     "A fox curled up asleep in tall grass",
     "Hot air balloons rising over a green valley"),
    ("k354",
     "A rocket launching from a launch pad with smoke billowing out",
     "Four friends taking a selfie together on a city rooftop"),
    ("k37b",
     "A galloping horse with its mane flying",
     "A dancer mid-leap with arms stretched out"),
    ("k6f6",
     "A city skyline at night with a crescent moon and a comet in the sky",
     "Children flying kites on a hill"),
    ("k9f6",
     "A rooster standing on a wooden fence in a farmyard",
     "A tugboat pushing a barge along a river past factory chimneys"),
    ("kdba",
     "A sailboat on the sea under a large sun",
     "A ringed planet with three moons over a rocky alien landscape"),
)

app = modal.App("chameleon-krea2-v8-eval")
volume = modal.Volume.from_name("chameleon-krea2-style-lora-v1", version=2)
image = (modal.Image.debian_slim("3.12")
         .pip_install("torch==2.9.1", "torchvision==0.24.1", extra_index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("huggingface_hub[hf_xet]>=1.5,<2", "transformers==5.24.1", "peft==0.22.0", "accelerate==1.16.0",
                      "safetensors", "sentencepiece", "open_clip_torch", "pillow", "numpy", "timm",
                      "https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip")
         .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/opt/v8eval/scripts:/opt/v8eval/src:"
               "/opt/v8eval/runs/krea2_textenc/upstream"}))
if modal.is_local():
    for name in LOCAL_CODE:
        image = image.add_local_file(ROOT / name, str(REMOTE / name))


def local_secret() -> list[Any]:
    """HF_TOKEN from the environment or the local token file, passed to the containers (never printed)."""
    if not modal.is_local():
        return []
    token = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    return [modal.Secret.from_dict({"HF_TOKEN": token})]


def checkpoints(files: list[str]) -> tuple[str, str, int, int]:
    """(final adapter path, middle checkpoint path, middle step, final step) of a finished v8 run."""
    steps = sorted(int(f.rsplit("step_", 1)[1].split(".")[0]) for f in files if f.startswith(f"{RUN}/ckpt/step_"))
    final = f"{RUN}/krea2_raw_lora_v8.safetensors"
    if final not in files or len(steps) < 2:
        raise RuntimeError(f"v8 is not finished: checkpoints {steps}, final present {final in files}")
    last = steps[-1]
    mid = min(steps[:-1], key=lambda s: (abs(s - last / 2), -s))  # a tie takes the later one
    return final, f"{RUN}/ckpt/step_{mid:04d}.safetensors", mid, last


def activate(pipe: Any, adapter: Path, name: str) -> None:
    """Load one adapter and require it to be the only active one (an inactive adapter would render plain raw)."""
    import krea2_turbo_lora_v5 as v5

    v5.attach_adapter(pipe, adapter, name=name)
    pipe.set_adapters(name)
    pipe.transformer.enable_adapters()
    if list(pipe.transformer.active_adapters()) != [name] or list(pipe.transformer.peft_config) != [name]:
        raise RuntimeError(f"expected only {name} active, got {pipe.transformer.active_adapters()}")


@app.function(image=image, cpu=4, memory=16384, volumes={"/cache": volume}, secrets=local_secret(), timeout=2400)
def stage() -> None:
    """Download the base weights, judges' backbones and adapters into the volume on cpu."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    import krea2_turbo_lora_v5 as v5

    checkpoints(HfApi().list_repo_files(OUT_REPO, repo_type="dataset"))  # fail before any gpu time
    snapshot_download(v5.RAW, revision=v5.RAW_REV, allow_patterns=[
        "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "vae/*", "transformer/*"])
    v5.processor_dir()
    for repo in ("xingpng/OneIG-StyleEncoder", "facebook/dinov2-base", "openai/clip-vit-large-patch14"):
        snapshot_download(repo, ignore_patterns=["*.msgpack", "*.h5", "flax*", "tf_*"])
    hf_hub_download("tomg-group-umd/CSD-ViT-L", "pytorch_model.bin")
    volume.commit()


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/cache": volume}, secrets=local_secret(),
              timeout=GPU_MAX_S, retries=0, max_containers=1)
def evaluate(new_refs: dict[str, bytes], skip_v7: bool) -> dict[str, bytes]:
    """Render the three adapters, score them, write the summary and sheets; returns the small outputs."""
    import gc
    import io

    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image, ImageOps

    import krea2_turbo_lora_v5 as v5
    from chameleon.judges import Judges
    from krea2_v6_adain_eval import arm_means, score_arm, warm_sheet
    from krea2_v7_raw_eval import load_raw_pipeline

    api = HfApi()
    out = Path("/cache/v8_eval")
    out.mkdir(parents=True, exist_ok=True)
    final, mid, mid_step, last_step = checkpoints(api.list_repo_files(OUT_REPO, repo_type="dataset"))

    _, cases, _ = v5.load_inputs(v5.Config.pairs_per_style, v5.Config.seed)
    refs: dict[str, Any] = {}
    rows: list[dict] = []
    for c in cases:
        if c.group == "locked12":
            refs[c.style] = v5.rgb(v5.hub_file(c.repo, c.file, c.rev))
            rows.append(dict(name=c.name, group="locked12", style=c.style, caption=c.caption, seed=c.seed))
    for sid, *prompts in PROMPTS:
        refs[sid] = Image.open(io.BytesIO(new_refs[sid])).convert("RGB")
        rows += [dict(name=f"{sid}_{slot}", group="handpicked13", style=sid, caption=p, seed=SEED)
                 for slot, p in zip("ab", prompts, strict=True)]
    arms = {"v8_final": (OUT_REPO, "dataset", final), "v8_mid": (OUT_REPO, "dataset", mid)}
    if not skip_v7:
        arms["v7"] = (V7_REPO, "model", V7_ADAPTER)

    def path(arm: str, row: dict) -> Path:
        # keyed by checkpoint step so a different run never reuses renders
        tag = {"v8_final": f"v8_s{last_step}", "v8_mid": f"v8_s{mid_step}"}.get(arm, arm)
        return out / "renders" / tag / f"{row['name']}.png"

    v7_old = Path(snapshot_download(V7_REPO, allow_patterns=[f"{V7_RUN}/renders/v7_raw_28step_ref512/*"]))
    if "v7" in arms:  # v7's locked12 raw renders already exist (same settings and seeds)
        for r in rows:
            if r["group"] == "locked12":
                path("v7", r).parent.mkdir(parents=True, exist_ok=True)
                v5.rgb(v7_old / V7_RUN / "renders/v7_raw_28step_ref512" / f"{r['name']}.png").save(path("v7", r))

    latency_file = out / f"latency_s{last_step}.json"
    latency: dict[str, float] = json.loads(latency_file.read_text()) if latency_file.exists() else {}
    todo = {a: [r for r in rows if not path(a, r).exists()] for a in arms}
    v5.say(f"to render: { {a: len(t) for a, t in todo.items()} }, v8 middle step {mid_step}, final {last_step}")
    if any(todo.values()):
        v5.tune_backends()
        root = Path(snapshot_download(v5.RAW, revision=v5.RAW_REV, allow_patterns=[
            "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "vae/*", "transformer/*"]))
        pipe = load_raw_pipeline(root, v5.processor_dir())
        cuda = torch.device("cuda")
        with torch.inference_mode():
            views = {s: [v5.vl_view(pipe, im)] for s, im in refs.items()}
            text = {r["name"]: pipe.encode_prompt(v5.TRIGGER + r["caption"], views[r["style"]], 1, 512, cuda) for r in rows}
            negative = {s: pipe.encode_prompt(v5.TRIGGER, v, 1, 512, cuda) for s, v in views.items()}
        for arm, (repo, kind, file) in arms.items():
            if not todo[arm]:
                continue
            activate(pipe, Path(hf_hub_download(repo, file, repo_type=kind)), arm)
            with torch.inference_mode():
                for n, r in enumerate(todo[arm]):
                    ref = ImageOps.fit(refs[r["style"]], (REF_PX, REF_PX), Image.Resampling.LANCZOS)
                    (emb, mask), (neg, neg_mask) = text[r["name"]], negative[r["style"]]
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    image_ = pipe(prompt_embeds=emb, prompt_embeds_mask=mask, negative_prompt_embeds=neg,
                                  negative_prompt_embeds_mask=neg_mask, image=ref, reference_max_pixels=REF_PX**2,
                                  kv_cache=False, height=RES, width=RES, num_inference_steps=STEPS, guidance_scale=CFG,
                                  generator=torch.Generator("cuda").manual_seed(r["seed"])).images[0]
                    torch.cuda.synchronize()
                    latency[f"{arm}/{r['name']}"] = time.perf_counter() - begin
                    path(arm, r).parent.mkdir(parents=True, exist_ok=True)
                    image_.save(path(arm, r))
                    latency_file.write_text(json.dumps(latency))
                    volume.commit()
                    v5.say(f"{arm} {n + 1}/{len(todo[arm])} {r['name']} {latency[f'{arm}/{r['name']}']:.1f} s")
            pipe.transformer.delete_adapters(arm)
            v5.commit(api, OUT_REPO, "dataset", {f"{RUN}/eval/renders/{arm}/{r['name']}.png": path(arm, r) for r in rows
                                                 if path(arm, r).exists()}, f"[{RUN}] eval renders {arm}", strict=False)
        del pipe, text, negative, views
        gc.collect()
        torch.cuda.empty_cache()

    judges = Judges()
    ims = {a: [v5.rgb(path(a, r)) for r in rows] for a in arms}
    records = {a: score_arm(judges, [r | dict(latency_s=latency.get(f"{a}/{r['name']}")) for r in rows], refs, ims[a])
               for a in arms}
    groups = ("locked12", "handpicked13")
    means = {g: {a: arm_means([x for x in records[a] if x["group"] == g]) for a in arms} for g in groups}
    paired = {g: {f"{a}_minus_v7": {k: round(means[g][a][k] - means[g]["v7"][k], 4)
                                    for k in ("csd", "oneig", "dino_gram", "dino_leakage", "clip_t")}
                  for a in ("v8_final", "v8_mid")} for g in groups} if "v7" in arms else {}
    summary = dict(means=means, paired=paired, checkpoints=dict(final_step=last_step, mid_step=mid_step, v7=V7_ADAPTER),
                   render=dict(base=v5.RAW, revision=v5.RAW_REV, steps=STEPS, cfg=CFG, res=RES, ref_px=REF_PX,
                               negative="trigger + same reference, empty caption", handpicked_seed=SEED),
                   gpu=torch.cuda.get_device_name(0), packages=v5.versions(), script_sha256=v5.digest(Path(__file__)),
                   latency_note="v7 locked12 renders are reused from the h200 run (no latency here)")
    v5.write(out / "eval_summary.json", summary)
    v5.write(out / "eval_records.json", records)
    columns = [a for a in ("v7", "v8_mid", "v8_final") if a in arms]
    titles = ["reference", *columns]
    for g in groups:
        idx = [i for i, r in enumerate(rows) if r["group"] == g]
        warm_sheet(titles, [[refs[rows[i]["style"]], *[ims[a][i] for a in columns]] for i in idx]).save(
            out / f"{g}_sheet.jpg", quality=90)
    names = ("eval_summary.json", "eval_records.json", *[f"{g}_sheet.jpg" for g in groups])
    v5.commit(api, OUT_REPO, "dataset", {f"{RUN}/eval/{n}": out / n for n in names}, f"[{RUN}] eval summary", strict=True)
    volume.commit()
    v5.say(f"means {json.dumps(means)}")
    return {n: (out / n).read_bytes() for n in names} | {
        f"renders/{a}/{r['name']}.png": path(a, r).read_bytes() for a in arms for r in rows}


@app.local_entrypoint()
def main(skip_v7: bool = False) -> None:
    """Stage on cpu, evaluate on gpu, pull the outputs into runs/krea2_v8_raw/eval/."""
    new_refs = {sid: (ROOT / REFS / f"{sid}.png").read_bytes() for sid, *_ in PROMPTS}
    stage.remote()
    files = evaluate.remote(new_refs, skip_v7)
    folder = ROOT / "runs" / RUN / "eval"
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    print(f"wrote {len(files)} files to {folder}")
