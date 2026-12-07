#!/usr/bin/env bash
# Nebius Serverless entrypoint for the unified multi-judge eval + held-out loss + sref + Phase 2 comparison suite.
set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN is not set (pass --env-secret HF_TOKEN=hf-token)}"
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
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME" /workspace/eval_suite /workspace/code

pip install -q "huggingface_hub[hf_xet]>=1.5,<2" "transformers==5.24.1" "peft==0.22.0" "accelerate==1.16.0" \
  safetensors sentencepiece pyarrow open_clip_torch pillow numpy \
  "https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip"

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("tensorkelechi/chameleon-krea2-cache", repo_type="dataset",
                  allow_patterns=["v5_turbo_cache/bundle/*", "p2_adapter/code/*", "eval_suite/code/*"],
                  local_dir="/workspace/code")
PY

cd /workspace/code/v5_turbo_cache/bundle
cp /workspace/code/p2_adapter/code/style_ref_adapter.py ./chameleon/style_ref_adapter.py
cp /workspace/code/eval_suite/code/judges.py ./chameleon/judges.py
cp /workspace/code/eval_suite/code/krea2_eval_suite.py ./krea2_eval_suite.py

python krea2_eval_suite.py --work /workspace/eval_suite --push
