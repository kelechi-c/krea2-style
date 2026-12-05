"""krea 2 style-reference set k1: 1000 new styles x 4 subjects, rendered with krea-2-raw like the original 219 crossed set.

prompt "<subject_prompt>, rendered in <style_prompt>." (same template as tensorkelechi/krea2-style-refs), 768 px, bf16,
one fixed seed per image, through kreaflash (bf16 tier a: compiled dit, no fp8, no step caching). K1_MODEL picks the
model: turbo (default; 8 steps, guidance 0) or raw (28 steps, guidance 3.5, as the original set; ~7x the dit forwards).
the pod needs the kreaflash source on PYTHONPATH (/content/q/kreaflash/src).

  build                 local: merge the reviewed style files into runs/krea2_styles_1k/matrix.json (4000 rows)
  stage                 pod: download krea-2-raw at the pinned revision
  run <shard> <shards>  pod: render a disjoint, resumable shard to /content/out/k1/images; push to hf every 100 images
  push <shard>          pod: push the finished shard (images + metadata) to the public hf dataset
  parquet               pod: push metadata.jsonl + pngs as parquet shards (data/), what the hf viewer reads
  sheets <dir>          local: one contact sheet per category (style rows x 4 subjects, style name on the left)
"""
from __future__ import annotations

import json
import os
import re
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STYLES = ROOT / "runs/krea2_styles_1k"
MATRIX = STYLES / "matrix.json"
OUT = Path("/content/out/k1")
HUB = Path("/hf/hub")
RAW, RAW_REV = "krea/Krea-2-Raw", "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603"
TURBO, TURBO_REV = "krea/Krea-2-Turbo", "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
MODEL = os.environ.get("K1_MODEL", "turbo")
REPO = "tensorkelechi/krea2-style-refs-k1" + ("" if MODEL == "turbo" else f"-{MODEL}")
SIZE, SEED0 = int(os.environ.get("K1_SIZE", "768")), 710_000  # rows 1-1146 at 768, the rest at 512
STEPS, GUIDANCE = (28, 3.5) if MODEL == "raw" else (8, 0.0)
COMPILE = os.environ.get("K1_COMPILE", "1") == "1"  # 0: eager kreaflash (no per-token-length recompiles)
FLASH = {"dit_mode": "default" if COMPILE else None, "text_mode": "default" if COMPILE else None,
         "vae_mode": "default" if COMPILE else None, "precision": "bf16",
         "dynamic_text": os.environ.get("K1_DYNAMIC", "0") == "1"}  # 1: compile once for all prompt lengths
FAMILIES = ("portrait_person", "animal_creature", "still_life_object", "architecture_interior",
            "street_vehicle_urban", "landscape_environment")
TEMPLATE = "{subject_prompt}, rendered in {style_prompt}."
Row = dict[str, Any]


def say(msg: str) -> None:
    """Timestamped lowercase log line."""
    print(f"[{time():.0f}] {msg}".lower(), flush=True)


def hf_token() -> str | None:
    """The pod's hf token, never logged or uploaded."""
    p = Path("/hf/token")
    return p.read_text().strip() if p.exists() else None


# ---- build (local) -------------------------------------------------------------------------------------------------


def build(files: list[Path]) -> list[Row]:
    """Validate the reviewed style rows and expand them into 4000 seeded render rows."""
    styles = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
    ids = [s["style_id"] for s in styles]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate style ids")
    rows = []
    for i, s in enumerate(sorted(styles, key=lambda s: s["style_id"])):
        fams = [x["family"] for x in s["subjects"]]
        if len(fams) != 4 or len(set(fams)) != 4 or not set(fams) <= set(FAMILIES):
            raise ValueError(f"{s['style_id']}: need 4 distinct families, got {fams}")
        s["style_prompt"] = s["style_prompt"].strip().rstrip(".")
        for j, sub in enumerate(s["subjects"]):
            sub["subject_prompt"] = sub["subject_prompt"].strip().rstrip(".")
            image_id = f"{s['style_id']}__{sub['subject_id']}"
            if not re.fullmatch(r"[a-z0-9_]+", image_id):
                raise ValueError(f"bad image id {image_id}")
            rows.append(dict(image_id=image_id, style_id=s["style_id"], style_name=s["style_name"],
                             category=s["category"], source=s["source"], style_prompt=s["style_prompt"],
                             subject_id=sub["subject_id"], family=sub["family"], subject_prompt=sub["subject_prompt"],
                             full_prompt=TEMPLATE.format(**s, **sub), seed=SEED0 + 4 * i + j,
                             file_name=f"images/{image_id}.png"))
    return rows


# ---- pod -----------------------------------------------------------------------------------------------------------


def model_dir() -> Path:
    """Local snapshot of the selected model; turbo borrows raw's text encoder, tokenizer and vae."""
    from huggingface_hub import snapshot_download

    raw = Path(snapshot_download(RAW, revision=RAW_REV, cache_dir=HUB, token=hf_token(),
                                 allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                                                 "vae/*"] + (["transformer/*"] if MODEL == "raw" else [])))
    if MODEL == "raw":
        return raw
    turbo = Path(snapshot_download(TURBO, revision=TURBO_REV, cache_dir=HUB, token=hf_token(),
                                   allow_patterns=["model_index.json", "scheduler/*", "transformer/*"]))
    for name in ("text_encoder", "tokenizer", "vae"):
        if not (turbo / name).exists():
            (turbo / name).symlink_to(raw / name, target_is_directory=True)
    return turbo


def stage() -> None:
    """Download the selected model at its pinned revision."""
    say(f"stage done: {model_dir()}")


def push(shard: int, rows: list[Row], tag: str) -> None:
    """Upload this shard's rendered pngs and its metadata to the public hf dataset (skip files already there)."""
    token = hf_token()
    if not token:
        say("skip hf push: no token")
        return
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=token)
    api.create_repo(REPO, repo_type="dataset", exist_ok=True, private=False)
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    from PIL import Image

    done = [r for r in rows if (OUT / r["file_name"]).is_file()]
    for r in done:  # resolution per row: the run switched from 768 to 512 mid-way
        with Image.open(OUT / r["file_name"]) as im:
            r["width"], r["height"] = im.size
    meta = OUT / "metadata.jsonl"  # the hf viewer only reads a file named metadata.jsonl
    meta.write_text("".join(json.dumps(r) + "\n" for r in done))
    ops = [CommitOperationAdd(path_in_repo=r["file_name"], path_or_fileobj=str(OUT / r["file_name"]))
           for r in done if r["file_name"] not in have]
    ops += [CommitOperationDelete(path_in_repo=f) for f in sorted(have)  # stale smoke-run shard files
            if f.startswith(("metadata-", "report-")) and f != f"report-{shard}.json"]
    for name in (meta.name, "config.json", f"report-{shard}.json"):
        if (OUT / name).exists():
            ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(OUT / name)))
    for k in range(0, len(ops), 400):
        api.create_commit(REPO, repo_type="dataset", operations=ops[k:k + 400],
                          commit_message=f"[k1] shard {shard} {tag} ({k // 400})")
    say(f"pushed shard {shard}: {len(done)}/{len(rows)} images, {len(ops)} files")


def run(shard: int, shards: int) -> None:
    """Render a disjoint resumable shard with krea-2-raw in bf16; push to hf every 100 images."""
    import torch
    from diffusers import Krea2Pipeline
    from kreaflash.pipeline import KreaFlashPipeline

    rows = json.loads(MATRIX.read_text())["rows"][shard::shards]
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_properties(0)
    config = dict(platform="runpod", gpu=gpu.name, model=RAW if MODEL == "raw" else TURBO,
                  revision=RAW_REV if MODEL == "raw" else TURBO_REV, engine="kreaflash", kreaflash_options=FLASH,
                  dtype="bfloat16", size=SIZE,
                  steps=STEPS, guidance_scale=GUIDANCE, negative_prompt="", template=TEMPLATE, seed0=SEED0,
                  shards=shards, matrix_sha256=sha256(MATRIX.read_bytes()).hexdigest(),
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  packages={n: version(n) for n in ("torch", "diffusers", "transformers")})
    (OUT / "config.json").write_text(json.dumps(config, indent=1))
    pipe = Krea2Pipeline.from_pretrained(model_dir(), torch_dtype=torch.bfloat16).to("cuda")
    if pipe.config.is_distilled != (MODEL == "turbo"):
        raise RuntimeError(f"loaded the wrong krea variant for {MODEL}")
    torch._dynamo.config.recompile_limit = 256
    torch._dynamo.config.accumulated_recompile_limit = 1024
    flash = KreaFlashPipeline.from_pipe(pipe, **FLASH)
    pending = [r for r in rows if not (OUT / r["file_name"]).is_file()]
    pending.sort(key=lambda r: ((r["seed"] - SEED0) % 4, r["seed"]))  # subject j of every style before j+1
    say(f"shard {shard}/{shards} on {gpu.name}: {len(pending)} of {len(rows)} to render")
    times: list[float] = []
    batch = int(os.environ.get("K1_BATCH", "1"))
    n = 0
    if batch > 1:
        pipe.to("cuda")  # kreaflash parks the vae / text encoder on cpu; the plain pipe call needs them on the gpu
    for k in range(0, len(pending), batch):
        chunk = pending[k:k + batch]
        t0 = time()
        if batch == 1:
            r = chunk[0]
            image, stats = flash(r["full_prompt"], seed=r["seed"], height=SIZE, width=SIZE, steps=STEPS,
                                 guidance_scale=GUIDANCE, negative_prompt="")
            flash.text.cache.pop(r["full_prompt"], None)
            if stats["precision"] != "bf16" or stats["fp8_steps"] != 0:
                raise RuntimeError(f"unexpected output for {r['image_id']}: {stats}")
            images = [image]
        else:  # plain diffusers batch: one generator per row keeps each row's seed
            images = pipe(prompt=[r["full_prompt"] for r in chunk], height=SIZE, width=SIZE,
                          num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                          generator=[torch.Generator("cuda").manual_seed(r["seed"]) for r in chunk]).images
        dt = (time() - t0) / len(chunk)
        for r, image in zip(chunk, images, strict=True):
            if image.size != (SIZE, SIZE):
                raise RuntimeError(f"unexpected size for {r['image_id']}: {image.size}")
            tmp = OUT / f"{r['file_name']}.tmp"
            image.save(tmp, format="PNG")
            tmp.replace(OUT / r["file_name"])
            times.append(dt)
            n += 1
            say(f"shard {shard}: {len(rows) - len(pending) + n}/{len(rows)} {r['image_id']} {dt:.2f} s/img b{batch}")
            if n % 100 == 0:
                push(shard, rows, f"{n} new")
    report = dict(shard=shard, gpu=gpu.name, batch=batch, size=SIZE, images=len(rows), rendered=len(times),
                  mean_s=sum(times) / max(len(times), 1), peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    (OUT / f"report-{shard}.json").write_text(json.dumps(report, indent=1))
    push(shard, rows, "done")


# ---- sheets (local) ------------------------------------------------------------------------------------------------


def sheets(src: Path) -> None:
    """One sheet per category and part: rows of styles (name left), 4 subject thumbnails each."""
    from PIL import Image, ImageDraw, ImageFont

    rows = json.loads(MATRIX.read_text())["rows"]
    out = src / "sheets"
    out.mkdir(exist_ok=True)
    thumb, label, per = 192, 260, 12
    font = ImageFont.load_default(size=16)
    by_cat: dict[str, list[list[Row]]] = {}
    for r in rows:
        group = by_cat.setdefault(r["category"], [])
        if not group or group[-1][0]["style_id"] != r["style_id"]:
            group.append([])
        group[-1].append(r)
    for cat, styles in by_cat.items():
        for part in range(0, len(styles), per):
            chunk = styles[part:part + per]
            sheet = Image.new("RGB", (label + 4 * thumb, len(chunk) * thumb), (246, 242, 234))
            draw = ImageDraw.Draw(sheet)
            for y, style in enumerate(chunk):
                words, line, lines = style[0]["style_name"].split(), "", []
                for w in words:
                    if len(line) + len(w) > 24:
                        lines.append(line)
                        line = ""
                    line = f"{line} {w}".strip()
                lines.append(line)
                draw.text((12, y * thumb + 12), "\n".join([style[0]["style_id"][:7], *lines]), fill=(40, 36, 30),
                          font=font)
                for x, r in enumerate(style):
                    p = src / r["file_name"]
                    if p.is_file():
                        sheet.paste(Image.open(p).convert("RGB").resize((thumb, thumb)), (label + x * thumb, y * thumb))
            sheet.save(out / f"{cat}_{part // per + 1:02d}.jpg", quality=88)
    say(f"sheets written to {out}")


def parquet() -> None:
    """Push the rendered set as parquet shards with embedded images (what the hf viewer reads reliably)."""
    from datasets import Dataset, Image

    rows = [json.loads(line) for line in (OUT / "metadata.jsonl").read_text().splitlines() if line.strip()]
    rows = [dict(r, image=str(OUT / r["file_name"])) for r in rows if (OUT / r["file_name"]).is_file()]
    ds = Dataset.from_list(rows).cast_column("image", Image())
    ds = ds.select_columns(["image"] + [c for c in ds.column_names if c != "image"])
    ds.push_to_hub(REPO, split="train", token=hf_token(), max_shard_size="400MB",
                   commit_message=f"[k1] parquet shards: {len(rows)} images")
    say(f"pushed parquet: {len(rows)} rows")


def main() -> None:
    """Dispatch the subcommand."""
    cmd = sys.argv[1]
    if cmd == "build":
        files = [STYLES / "styles_k1.jsonl"]
        rows = build(files)
        MATRIX.write_text(json.dumps(dict(template=TEMPLATE, rows=rows), indent=0))
        say(f"matrix: {len(rows)} rows from {len({r['style_id'] for r in rows})} styles")
    elif cmd == "stage":
        stage()
    elif cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "push":
        shard, shards = int(sys.argv[2]), int(sys.argv[3])
        push(shard, json.loads(MATRIX.read_text())["rows"][shard::shards], "manual")
    elif cmd == "parquet":
        parquet()
    elif cmd == "sheets":
        sheets(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
