set -e
export PIP_BREAK_SYSTEM_PACKAGES=1
cd /content/q
export PYTHONPATH=/content/q/src:/content/q:/content/q/runs/krea2_textenc/upstream HF_XET_HIGH_PERFORMANCE=1
pip uninstall -y -q torchao || true
pip install -q diffusers==0.43.0 transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 open_clip_torch safetensors sentencepiece pyarrow
python scripts/runpod_krea2_neuron_audit.py stage
echo SETUP_OK
