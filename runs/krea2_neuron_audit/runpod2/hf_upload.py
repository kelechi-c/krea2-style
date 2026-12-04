"""upload this run's outputs and staged inputs to the private hf dataset repo (never the token)."""
import json, os, shutil, sys, time
from pathlib import Path
from huggingface_hub import HfApi
REPO = "tensorkelechi/chameleon-krea2-cache"
token = Path("/hf/token").read_text().strip()
api = HfApi(token=token)
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
stage = Path("/content/hf_stage"); shutil.rmtree(stage, ignore_errors=True)
for name in sys.argv[1:]:
    if name == "audit":
        (stage / "audit").mkdir(parents=True, exist_ok=True)
        for p in Path("/content/out/audit").iterdir():
            (stage / "audit" / p.name).symlink_to(p)
    if name == "inputs":
        (stage / "inputs").mkdir(parents=True, exist_ok=True)
        for src, dst in (("/content/inputs_audit", "inputs_audit"), ("/content/inputs/cases.json", "inputs/cases.json"), ("/content/inputs/refs", "inputs/refs")):
            if Path(src).exists(): (stage / "inputs" / dst.split("/")[-1] if False else stage / "inputs" / Path(dst).name).symlink_to(src)
readme = f"""# chameleon krea2 cache (private)
run date {time.strftime('%Y-%m-%d', time.gmtime())}. krea2 --sref neuron audit (scripts/runpod_krea2_neuron_audit.py in kelechi-c/krea2-style).
- audit/: stats_{{crossed,mega}}.npz (per-image neuron statistics of 5 layers + txt_in output), tokens_{{crossed,mega}}.npy (txt_in output per token, fp16; all 959 crossed images, every 4th of 8000 megastyle), labels_*.json, analysis.npz/json, config.json, extract_receipt.json, causal*.json and renders, space/ (default code space refit on 1119 styles, npz + refit_stats.json), atlas_lw0.{{jpg,md}}.
- inputs/: inputs_audit (metadata_v3.jsonl, cases.json, 4 locked refs) and the showcase cases/refs. not included: model weights (krea/Krea-2-Turbo {os.environ.get('TURBO','98e0fe11')}, Krea-2-Raw 6b0ece7f, Qwen3-VL-4B processor ebb281ec, ostris/krea2_turbo_style_reference 269e1e42: pods download them directly), the MegaStyle rows (first 8000 of tencent/MegaStyle-1.4M train-00012.parquet, read by range requests, no local file), the sref space npz files of the laptop (not used by this run).
- crossed dataset: tensorkelechi/krea2-style-refs @ 989934cee637f39dfd7be5107a691be408327a71.
"""
(stage / "README.md").write_text(readme)
api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="dataset", commit_message="[audit] neuron audit outputs and inputs")
info = api.dataset_info(REPO)
print("UPLOADED", REPO, info.sha, flush=True)
