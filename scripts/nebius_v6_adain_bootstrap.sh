#!/usr/bin/env bash
# nebius serverless job entrypoint for krea2 turbo style lora v6 = normal rank-32 lora + latent adain, no perceiver adapter
# (inject at /opt/v6/bootstrap.sh, run with `bash`).
# image: pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime. needs HF_TOKEN (env secret). every stage is idempotent and
# keeps its state on the public hub, so a preempted or timed-out job is simply launched again with the same command.
# reuses the 17-shard v5_turbo_cache vae cache (no caching) and writes everything to krea2-style-lora/v6_turbo_adain/.
# optional env: V6_DEADLINE_MIN (train checkpoints, pushes and exits 3 after this many minutes), V6_BUNDLE_REV.
set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN is not set (pass --env-secret HF_TOKEN=<mysterybox secret>)}"
# normalize HF_TOKEN: strip whitespace/newlines and unwrap JSON if MysteryBox injected a key-value dict (never echo)
HF_TOKEN=$(python3 - <<'PY'
import json, os
raw = os.environ["HF_TOKEN"].strip()
if raw.startswith("{"):
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and obj:
            raw = str(obj.get("HF_TOKEN") or obj.get("value") or next(iter(obj.values()))).strip()
    except Exception:
        pass
print(raw, end="")
PY
)
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export HF_HOME=/workspace/hf V5_WORK=/workspace/v6 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTORCH_ALLOC_CONF=expandable_segments:True
CODE=/workspace/code
mkdir -p "$HF_HOME" "$V5_WORK" "$CODE"
RUN=v6_turbo_adain
ADAPTER=krea2_turbo_lora_v6_adain.safetensors

say() { echo "[bootstrap $(date -u +%H:%M:%S)] $*"; }

say "gpu / disk"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -1

say "pip (pins from runs/krea2_v4_on_turbo/config.json; diffusers at the commit the colab / runpod runs used)"
pip install -q "huggingface_hub[hf_xet]>=1.5,<2" "transformers==5.24.1" "peft==0.22.0" "accelerate==1.16.0" \
  safetensors sentencepiece pyarrow open_clip_torch pillow numpy \
  "https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip"
python - <<'PY'
import os, torch, diffusers, transformers, peft
from huggingface_hub import HfApi
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("diffusers", diffusers.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
assert torch.cuda.is_available(), "no cuda device"
tok = os.environ.get("HF_TOKEN", "")
print("hf_token_len", len(tok), "starts_hf_", tok.startswith("hf_"))
print("hf_whoami", HfApi(token=tok).whoami()["name"])
PY

say "code bundle from the public cache repo"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("tensorkelechi/chameleon-krea2-cache", repo_type="dataset", allow_patterns=["v6_turbo_adain/code/*"],
                  local_dir=os.environ.get("CODE_DIR", "/workspace/code"), revision=os.environ.get("V6_BUNDLE_REV") or None)
PY
cd "$CODE/v6_turbo_adain/code"
ls -R . | head -40
SCRIPT=krea2_turbo_lora_v5.py
RUNFLAGS=(--work "$V5_WORK" --run-prefix "$RUN" --adapter-name "$ADAPTER")

say "stage 1/4 cache check (the 17 v5_turbo_cache shards exist on the hub; this only verifies the manifest sha, no encoding)"
python "$SCRIPT" cache --work "$V5_WORK"
say "stage 2/4 train: normal rank-32 lora + latent adain (resumes from the newest $RUN checkpoint on the hub)"
python "$SCRIPT" train "${RUNFLAGS[@]}" --steps 1000 --adain-weight 0.08 --adain-t-max 0.6 --deadline-min "${V6_DEADLINE_MIN:-125}"
say "stage 3/4 sref fisher space fit with the v6 lora attached (skips when $RUN/sref/fit_stats.json is on the hub)"
python "$SCRIPT" sref "${RUNFLAGS[@]}"
say "stage 4/4 five-judge locked12 eval of v6_adain_ref512 and v6_adain_sref_fisher + baseline re-scores + sheet (skips when $RUN/eval_summary.json is on the hub)"
python krea2_v6_adain_eval.py --work "$V5_WORK" --run-prefix "$RUN" --adapter-name "$ADAPTER"
say "all stages done"
