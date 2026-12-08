#!/usr/bin/env bash
# nebius serverless entrypoint for krea-2 v8 raw style lora training (scripts/krea2_v8_raw_train.py), preemptible h100.
# launch with scripts/nebius_v8_raw_launch.sh (it uploads the code bundle to the private repo first). inject at
# /opt/v8/bootstrap.sh, run with `bash`. image: pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime.
# secrets: HF_TOKEN (required), WANDB_API_KEY (optional). env: JOB_CREATED (unix time of `job create`, the nebius timeout
# counts from there), V8_TRAIN_END_MIN (training ends this long after creation), V8_HARD_MIN (self-stop).
set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN is not set (pass --env-secret HF_TOKEN=<secret>)}"
# normalize secrets: strip whitespace and unwrap the key-value json MysteryBox may inject (never echoed)
unwrap() {
  NAME="$1" python3 - <<'PY'
import json, os
name = os.environ["NAME"]
raw = os.environ.get(name, "").strip()
if raw.startswith("{"):
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and obj:
            raw = str(obj.get(name) or obj.get("value") or next(iter(obj.values()))).strip()
    except Exception:
        pass
print(raw, end="")
PY
}
HF_TOKEN=$(unwrap HF_TOKEN)
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
if [ -n "${WANDB_API_KEY:-}" ]; then WANDB_API_KEY=$(unwrap WANDB_API_KEY); export WANDB_API_KEY; fi
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTORCH_ALLOC_CONF=expandable_segments:True HF_XET_HIGH_PERFORMANCE=1
mkdir -p "$HF_HOME" /workspace/krea2_v8_raw /workspace/code

say() { echo "[v8 $(date -u +%H:%M:%S)] $*"; }
JOB_CREATED="${JOB_CREATED:-$(date +%s)}"
export JOB_CREATED
HARD_AT=$((JOB_CREATED + ${V8_HARD_MIN:-53} * 60))

say "gpu / disk ($(( $(date +%s) - JOB_CREATED )) s since job creation)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -1

say "pip (v7 pins)"
pip install -q "huggingface_hub[hf_xet]>=1.5,<2" "transformers==5.24.1" "accelerate==1.16.0" "peft==0.22.0" safetensors sentencepiece \
  pillow numpy "https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip"
pip install -q "wandb>=0.19,<1" || say "warning: wandb did not install"

say "code from the private repo"
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("tensorkelechi/chameleon-private-eval", repo_type="dataset", allow_patterns=["krea2_v8_raw/code/*"],
                  local_dir="/workspace/code")
PY

python - <<'PY'
import os, sys
sys.path.insert(0, "/workspace/code/krea2_v8_raw/code")
import torch, torchvision  # noqa: F401
import krea2_v8_raw_train as v8
import ostris_krea2_edit_pipeline, chameleon.krea2_sref  # noqa: F401
assert torch.cuda.is_available(), "no cuda device"
print("torch", torch.__version__, torch.cuda.get_device_name(0), v8.v5.versions())
PY

LEFT=$((HARD_AT - $(date +%s)))
say "training, self-stop in ${LEFT} s"
timeout --signal=INT --kill-after=30 "$LEFT" python /workspace/code/krea2_v8_raw/code/krea2_v8_raw_train.py \
  --work /workspace/krea2_v8_raw --train-end-min "${V8_TRAIN_END_MIN:-48}"
say "v8 train done ($(( $(date +%s) - JOB_CREATED )) s since job creation)"
