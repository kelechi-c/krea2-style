set -e
cd /content/q
export PYTHONPATH=/content/q/src:/content/q:/content/q/runs/krea2_textenc/upstream
T=/hf/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7
P=/hf/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17
begin=$(date +%s)
python -m chameleon.krea2_sref --space /content/space --sref 42 --prompt "a red fox sitting on a snowy stone bridge" --seed 4101 --out /content/out/smoke_sref42.png --turbo $T --lora /content/inputs/adapters/krea2_style_reference.safetensors --processor $P
echo "smoke wall $(( $(date +%s) - begin ))s"
nvidia-smi --query-gpu=memory.used --format=csv
echo SMOKE_OK
