# Chameleon-K2 — Native `krea/Krea-2-Raw` On-Policy `kv_cache=True` Style LoRA

Standalone training, evaluation, and Hugging Face publishing pipeline for **Chameleon-K2 Style LoRA v1**: a native **pure BF16 `krea/Krea-2-Raw`** Rank-16 Style LoRA trained **on-policy with `kv_cache=True` one-way reference attention** at `512×512` reference resolution.

## Why This Architecture?

Compared to standard `Krea-2-Turbo` two-way reference LoRAs (like Ostris):
- **Base model:** Pure unquantized, undistilled **BF16 `krea/Krea-2-Raw`** (never Turbo, FP8, or GGUF).
- **On-policy `kv_cache=True` (`512px` ref):** The reference image is encoded once at `t=0` to cache `(K_ref, V_ref)` for all 28 DiT blocks. Target latents attend **one-way** to `[text_tokens, K_ref, V_ref]` (reference tokens never mutate). Inference runs at **~1.1× base speed** instead of 3–4× slower, with **zero** off-policy KV-cache quality drop.
- **Crossed-pair disentanglement:** Trained on [`tensorkelechi/krea2-style-refs`](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs) (`1,312` filtered directed pairs across `70` train styles with `csd_within >= 0.35`, where reference and target **never** share a subject, plus `12` completely unseen held-out eval styles).

---

## Hardware & Environment Requirements

- **GPU:** Single NVIDIA GPU with **≥ 40 GB VRAM** (`A100-40GB`, `A100-80GB`, `H100-80GB`, `H200`, or `L40S-48GB`).
  - Pure BF16 `krea/Krea-2-Raw` DiT is `~31.8 GiB`. The trainer pre-caches VAE latents (`768px` target + `512px` ref) and `Qwen3-VL` text embeddings first, then **completely unloads VAE + Qwen3-VL** before DiT training so peak VRAM stays `< 38 GiB` on 40 GB A100 (and automatically scales microbatch up on 80 GB GPUs via its isolated 10-step smoke test).
  - **Do NOT quantize** the base model unless explicitly instructed.
- **Disk:** `>= 80 GB` free for Hugging Face model weights (`krea/Krea-2-Raw`, `CSD-ViT-L`, `dinov2-base`, CLIP) and feature cache. Set `HF_HOME` to a large volume if `/` is small.
- **Auth:**
  - `HF_TOKEN` with **write** access to [`tensorkelechi/krea2-style-lora`](https://huggingface.co/tensorkelechi/krea2-style-lora) (public model repo; created automatically if missing).
  - Dataset [`tensorkelechi/krea2-style-refs`](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs) is **public** (no token needed to read).

---

## Quickstart (Any Linux GPU Box / Cloud Pod / Agent)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/kelechi-c/krea2-style.git
cd krea2-style

# Ensure PyTorch with CUDA is installed, then install pinned diffusers/transformers:
pip install -r requirements.txt
```

### 2. Set Environment Variables

```bash
export HF_TOKEN="hf_..."                  # Required for pushing checkpoints & evals to HF Hub
export HF_HOME="/workspace/hf_cache"      # Point to a disk with >= 80 GB free
export PYTHONPATH="src:scripts"
```

### 3. Verify Inputs Locally (`--dry-run`, 0 GPU required)

```bash
python scripts/colab_krea2_style_lora.py --dry-run
```

Expected output confirms:
- `1,312` filtered directed training pairs across `70` train styles (`csd_within >= 0.35`)
- `12` exact Phase 1 holdout eval pairs & seeds
- `24` verified Phase 1 baseline renders (`base_no_style` + `slot_b_pre_txtfusion`)

### 4. Run Full Pipeline (Pre-Cache → Smoke Test → 1,500-Step Train → Eval → HF Push)

```bash
python scripts/colab_krea2_style_lora.py --output runs/krea2_style_lora
```

What this single command does automatically:
1. **Manifest verification:** Checks local `runs/krea2_style_refs/*.jsonl` hashes against the pinned revision of `tensorkelechi/krea2-style-refs`.
2. **Feature pre-cache:** Encodes `768×768` target VAE latents, `512×512` reference VAE latents, and `Qwen3-VL` caption embeddings in BF16, saves them to `runs/krea2_style_lora/cache/`, and unloads VAE + text encoder.
3. **10-step smoke test:** Verifies **bitwise `scale=0` parity** against stock `krea/Krea-2-Raw`, picks the fastest VRAM-safe `(microbatch, differentiable_ref, torch.compile)` mode for your GPU, and verifies finite non-zero gradients.
4. **Training (`1,500` optimizer steps):**
   - Rank-16 (`alpha=16`) LoRA on `to_q`, `to_k`, `to_v`, `to_out.0` across all 28 DiT blocks (`0..27`).
   - `eff_batch=8`, fused `AdamW`, `lr=1e-4`, cosine schedule with `100`-step warmup, logit-normal timestep sampling, `10%` reference dropout, FP32 flow-matching velocity loss.
   - **Auto-pushes checkpoints every 500 steps** (`step_0500`, `step_1000`, `krea2_style_lora.safetensors`) to public HF repo **`tensorkelechi/krea2-style-lora`**.
5. **Held-out evaluation (all 12 unseen eval styles, exact Phase 1 seeds):**
   - Renders `768×768` (28 steps, `guidance=3.5`, `kv_cache=True`, `512px` ref) for all 12 eval styles at `scale=1.0`, plus a 3-style **strength dial sweep** (`scale = 0.0, 0.5, 1.0, 1.5`).
   - Scores **CSD ↑**, **DINOv2 leakage ↓**, **CLIP-T ↑**, and **Latency (`s/img`) ↓**.
   - Generates labeled visual contact sheets:
     - `runs/krea2_style_lora/lora_vs_phase1_sheet.jpg` (`Ref Style | Base | Phase 1 Slot B | Style LoRA | Target GT`)
     - `runs/krea2_style_lora/lora_dial_sheet.jpg` (`scale = 0.0, 0.5, 1.0, 1.5`)
   - **Auto-pushes** final weights, renders, contact sheets, `summary.json`, `records.json`, `config.json`, and `README.md` to **`tensorkelechi/krea2-style-lora`**.

---

## Pushing Results Back to GitHub (Optional)

Large binaries (`*.safetensors`, `*.pt`, caches) belong on Hugging Face (`tensorkelechi/krea2-style-lora`). To also commit the lightweight evaluation summary and visual contact sheets to GitHub:

```bash
git add runs/krea2_style_lora/{summary.json,records.json,config.json,lora_vs_phase1_sheet.jpg,lora_dial_sheet.jpg}
git commit -m "Add Krea-2-Raw Style LoRA v1 eval summary and contact sheets"
git push origin main
```

---

## Matched Baselines to Beat (12 Unseen Eval Styles)

Every run is evaluated on the exact same 12 cross-family held-out pairs & seeds from Phase 1:

| Method | Held-Out CSD ↑ | DINOv2 Leakage ↓ | CLIP-T ↑ | Latency (`s/img`, H100) ↓ |
|---|---:|---:|---:|---:|
| `Base (no style)` | `0.1263` | `0.0366` | `0.3043` | `7.312` |
| `Phase 1 · Slot A (Painter Gates)` | `0.1794` | `0.0439` | `0.2938` | `7.413` |
| `Phase 1 · Slot B (Pre-txtfusion 64-D)` | `0.2983` | `0.0730` | `0.2807` | `7.292` |
| **`Style LoRA v1 (kv_cache=True, 512px ref)`** | **Target: > 0.42** | **Target: < 0.11** | **Target: > 0.27** | **Target: ~7.5–8.5** |

---

## Repo Structure

```text
scripts/
  colab_krea2_style_lora.py   # Main end-to-end trainer, evaluator, sheet builder & HF publisher
  krea2_phase1_model.py       # Krea-2-Raw DiT forward, RoPE, and attention helpers
src/chameleon/
  judges.py                   # CSD-ViT-L, DINOv2-base, and CLIP-T evaluation judges
tools/
  colab_krea2_style_lora.py   # Optional guarded Google Colab CLI launcher
runs/krea2_style_refs/        # Pinned dataset manifests (metadata, pairs_train, pairs_eval)
runs/krea2_phase1_ab/         # Pinned Phase 1 baseline metrics & 24 comparison PNGs
requirements.txt              # Pinned Python dependencies
```

---

## Experimental: `--sref` style codes on Krea-2-Turbo (work in progress)

`src/chameleon/krea2_sref.py` adds 108 style tokens to the text tokens of `krea/Krea-2-Turbo` + the Ostris
style-reference LoRA, with no training. A style comes from an integer code (`--sref 42`, a PCA space of per-style mean
token blocks) or from a picture (`--sref-image`, a 64-d Fisher-debiased space read through Qwen3-VL -> `text_fusion`
-> `txt_in`). `--sw` sets the strength.

- `scripts/colab_krea2_sref_build.py`, `_extend.py`, `_v2.py`: fit the spaces and run the benchmarks against Lyra.
- `scripts/colab_krea2_sref_showcase.py`: 16 handpicked references and 6 codes at `--sw 1.5`.
- `runs/krea2_sref*/`: configs and summaries (the fitted `.npz` spaces are not in git).

Gate test (`scripts/runpod_krea2_gate.py`, `Gate(first_step, first_block)` in `krea2_sref.py`, results in
`runs/krea2_sref_gate/`): 7 codes x 4 prompts and 4 locked styles x 2 prompts, same seeds, `--sw 1.5`.
Masking the style keys in blocks 0-9 keeps the style (code within-CSD .564 vs .581) and lowers cross-prompt DINO a
little (.038 -> .031; the copying code 271828 .069 -> .045), one seed, so a weak result. Dropping style tokens in
steps 0-1 removes most of the style (CSD .325), it does not separate style from copying.
The 44-render showcase is in `runs/krea2_sref_showcase/` (RunPod A40, about $0.42 for both).

Neuron audit (`scripts/runpod_krea2_neuron_audit.py`, `src/chameleon/neuron_audit.py`, results in
`runs/krea2_neuron_audit/`): 5 neuron layers on the style path plus the `txt_in` output as a non-privileged control,
959 crossed style x subject images and 8000 MegaStyle images, label-permutation nulls, pre-registered clean rule.
Subject variance dominates every unit (median subject eta-squared about .4-.5, same for random directions), so the literal
rule calls most units content-clean. Against random unit directions the SwiGLU / GELU units are heavier-tailed
(style-minus-subject margin 99.9th percentile .35 vs .05 in `lw0`, .68 vs .31 in the `txt_in` GELU hidden) and
the `txt_in` output is not, so the neuron basis is mildly privileged. Mean-ablating the 500 most content-clean `lw0`
units is indistinguishable from ablating random units (CSD .278 vs .281). Qwen3-VL picture reads use a linear patch embed
(`fast_patch_embed`) instead of the bf16 Conv3d fallback: 0.38 to about 26-45 img/s on an A40.

Sparse autoencoder and steering (`src/chameleon/sae.py`, `scripts/runpod_krea2_sae.py`, `scripts/runpod_krea2_steer.py`, results in
`runs/krea2_sae/` and `runs/krea2_steer/`): a top-k SAE (8192 latents, k 64, top-1024 PCA with mild whitening, residual aux-k, no
resampling) on the `txt_in` image tokens of 30k pictures reaches image-token FVU .07 with .2% dead latents (an unwhitened
16k version had 59% dead). Of 8192 latents, 78 are style-clean and 2490 content-clean by the audit rule. Steering the
style tokens (content latents or neurons zeroed, style latents x1.5, random controls of the same size, error term kept) does not
separate style from copying: every arm moves CSD and DINO along the same line, and random ablations behave like the content
ablations. One seed, 36 image cells and 14 code cells per arm; chart in `runs/krea2_steer/tradeoff.png`.

Ideas for cutting copying (`scripts/runpod_krea2_ideas.py`, `runs/krea2_ideas/`): on the showcase setup (one seed) style tokens
reaching only DiT blocks 10-27 keep the style but raise DINO (.087 to .119); a jigsaw reference or shuffled image tokens lower
CSD and leave DINO unchanged; a Fisher code space fit on 1119 styles lowers the copying code's DINO (.143 to .090) but makes
all codes look alike, and the plain PCA refit barely stylises. Nothing lowers DINO at equal CSD.
