set -e
export PIP_BREAK_SYSTEM_PACKAGES=1
cd /content/q
export PYTHONPATH=/content/q/src:/content/q:/content/q/runs/krea2_textenc/upstream HF_XET_HIGH_PERFORMANCE=1
(cd /content/space && sha256sum -c SHA256SUMS)
pip uninstall -y -q torchao || true
pip install -q diffusers==0.43.0 transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 open_clip_torch safetensors sentencepiece
pip freeze | grep -iE '^(torch|diffusers|transformers|peft|accelerate|numpy|open.clip)' 
python scripts/colab_krea2_sref_showcase.py stage
nvidia-smi --query-gpu=name,memory.total --format=csv
echo SETUP_OK
