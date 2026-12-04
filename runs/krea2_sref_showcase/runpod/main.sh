set -e
cd /content/q
export PYTHONPATH=/content/q/src:/content/q:/content/q/runs/krea2_textenc/upstream
python scripts/colab_krea2_sref_showcase.py run
echo SHOW_OK
python scripts/runpod_krea2_gate.py run
echo GATE_OK
