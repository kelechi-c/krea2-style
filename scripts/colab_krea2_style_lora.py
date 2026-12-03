"""Train and evaluate the read-only Krea-2-Raw reference LoRA on Colab A100."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import cos, isfinite, pi
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any, Callable
import gc
import json
import os
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runs/krea2_style_refs"
PHASE1 = ROOT / "runs/krea2_phase1_ab"
OUTPUT = ROOT / "runs/krea2_style_lora"
DATASET = "tensorkelechi/krea2-style-refs"
RAW = "krea/Krea-2-Raw"
HUB = "tensorkelechi/krea2-style-lora"
BASE = "base_no_style"
SLOT_B = "slot_b_pre_txtfusion"
STYLE = "style_lora"
DTYPE = torch.bfloat16
GIB = 2**30
SCALES = (0.0, 0.5, 1.0, 1.5)
MANIFEST_FILES = ("metadata.jsonl", "pairs_train.jsonl", "pairs_eval.jsonl")
TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
METRICS = ("csd", "dino_leakage", "clip_t", "latency_s")
REQUIRED = ("krea2_style_lora.safetensors", "lora_vs_phase1_sheet.jpg", "lora_dial_sheet.jpg",
            "summary.json", "records.json", "config.json")
Row = dict[str, Any]
KV = tuple[Tensor, Tensor]
LoRA = tuple[KV, KV, KV, KV]
BlockFn = Callable[..., tuple[Tensor, Tensor, Tensor]]


@dataclass(frozen=True)
class Config:
    """Training and sampling settings for the pinned Phase 1 inputs."""

    seed: int = 12031203
    resolution: int = 768
    reference_resolution: int = 512
    text_max_length: int = 512
    csd_min: float = 0.35
    rank: int = 16
    alpha: int = 16
    eff_batch: int = 8
    smoke_steps: int = 10
    steps: int = 1500
    lr: float = 1e-4
    warmup: int = 100
    weight_decay: float = 0.01
    logit_mean: float = 0.0
    logit_std: float = 1.0
    reference_dropout: float = 0.1
    inference_steps: int = 28
    guidance: float = 3.5


@dataclass(frozen=True)
class Inputs:
    """Verified dataset membership and matched Phase 1 results."""

    phase1: Row
    comparisons: dict[tuple[str, str], Row]
    metadata: dict[str, Row]
    train: list[Row]
    evaluation: list[Row]


@dataclass(frozen=True)
class TrainMode:
    """Execution settings selected by the isolated training smoke test."""

    microbatch: int
    differentiable_ref: bool
    compile: bool


def read_json(path: Path) -> Any:
    """Load one JSON file."""
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    """Replace a JSON receipt after successful serialization."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def log(message: str) -> None:
    """Flush progress for the Colab watchdog."""
    print(message, flush=True)


def digest(path: Path) -> str:
    """Hash a provenance input or output artifact."""
    return sha256(path.read_bytes()).hexdigest()


def load_inputs(manifest: Path, phase1: Path, cfg: Config) -> Inputs:
    """Verify the exact Phase 1 split, filter, seeds and comparison pixels."""
    config = read_json(phase1 / "config.json")
    if (config["dataset"], config["raw_model"], config["training"]["seed"]) != (DATASET, RAW, cfg.seed):
        raise ValueError("unexpected phase 1 provenance")
    if tuple(config["strength_scales"]) != SCALES or config["training"]["resolution"] != cfg.resolution:
        raise ValueError("unexpected phase 1 render configuration")
    parsed = []
    for name in MANIFEST_FILES:
        path = manifest / name
        if digest(path) != config["manifest_sha256"][name]:
            raise ValueError(f"manifest checksum mismatch: {name}")
        parsed.append([json.loads(line) for line in path.read_text().splitlines() if line])
    metadata, candidates, held_out = parsed
    images = {row["image_id"]: row for row in metadata}
    if (len(images), len(candidates), len(held_out)) != (438, 1560, 144):
        raise ValueError("unexpected dataset cardinalities")
    train = [row for row in candidates if all(
        images[row[key]]["csd_within_mean"] >= cfg.csd_min for key in ("ref_image_id", "target_image_id")
    )]
    train_styles = {row["style_id"] for row in train}
    if (len(train), len(train_styles)) != (1312, 70):
        raise ValueError("unexpected train filter result")
    families: dict[str, list[Row]] = defaultdict(list)
    for row in held_out:
        ref = images[row["ref_image_id"]]
        target = images[row["target_image_id"]]
        if ref["family"] != target["family"]:
            families[row["style_id"]].append(row)
    rng = Random(cfg.seed)
    expected = []
    for group in sorted(families.values(), key=lambda g: g[0]["style_id"]):
        pair = rng.choice(sorted(group, key=lambda row: (row["ref_image_id"], row["target_image_id"])))
        ref, target = (images[pair[k]] for k in ("ref_image_id", "target_image_id"))
        expected.append(pair | dict(seed=rng.randrange(2**31), ref_family=ref["family"],
                                    target_family=target["family"], style_name=ref["style_name"]))
    evaluation = config["eval_pairs"]
    if len(evaluation) != 12 or evaluation != expected or train_styles & set(families):
        raise ValueError("eval pairs or seeds differ from the phase 1 selection")
    dial = config["dial_styles"]
    if len(dial) != 3 or len(set(dial)) != 3 or set(dial) - set(families):
        raise ValueError("invalid phase 1 dial selection")
    compared = {(row["style_id"], row["arm"]): row for row in read_json(phase1 / "records.json")["ab"]
                if row["arm"] in (BASE, SLOT_B)}
    for row in evaluation:
        for arm in (BASE, SLOT_B):
            historical = compared[row["style_id"], arm]
            if any(historical[key] != value for key, value in row.items()):
                raise ValueError(f"phase 1 comparison record differs: {row['style_id']}/{arm}")
            path = phase1 / historical["path"]
            if digest(path) != historical["sha256"]:
                raise ValueError(f"phase 1 pixel checksum differs: {path}")
    return Inputs(config, compared, images, train, evaluation)


def learning_rate(step: int, cfg: Config) -> float:
    """Linearly warm up to the configured rate, then cosine decay."""
    if step <= cfg.warmup:
        return cfg.lr * step / cfg.warmup
    progress = (step - cfg.warmup) / (cfg.steps - cfg.warmup)
    return cfg.lr * (1 + cos(pi * progress)) / 2


def memory() -> Row:
    """Report peak allocations and reserved memory plus current external usage."""
    free, total = torch.cuda.mem_get_info()
    external = max(0, total - free - torch.cuda.memory_reserved())
    return dict(allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                reserved_gib=torch.cuda.max_memory_reserved() / GIB,
                reserved_plus_external_gib=(torch.cuda.max_memory_reserved() + external) / GIB)


def release_cuda() -> None:
    """Release unused tensors and CUDA allocator segments between stages."""
    gc.collect()
    torch.cuda.empty_cache()


def pinned_model(data: Inputs) -> Path:
    """Fetch only the pinned Diffusers component files of gated Krea-2-Raw."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(RAW, revision=data.phase1["raw_revision"], token=True,
                                  allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*",
                                                  "tokenizer/*", "transformer/*", "vae/*"],
                                  max_workers=4))


def picture(row: Row, revision: str) -> Any:
    """Read a source RGB image from the pinned public dataset."""
    from PIL import Image
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, row["file_name"], revision=revision, repo_type="dataset", token=False)
    with Image.open(path) as image:
        return image.convert("RGB")


def save_features(path: Path, tensors: Row) -> None:
    """Atomically save compact CPU copies of BF16 GPU features."""
    tmp = path.with_suffix(".tmp")
    torch.save({key: value.cpu().contiguous().clone() for key, value in tensors.items()}, tmp)
    tmp.replace(path)


def features(path: Path) -> Row:
    """Load validated data-only tensor records on demand."""
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def cache_inputs(path: Path, folder: Path, data: Inputs, cfg: Config, batch: int) -> Row:
    """Pre-cache both latent resolutions and every native Qwen3-VL caption."""
    from diffusers import Krea2Pipeline

    folder.mkdir(parents=True, exist_ok=True)
    pipe = Krea2Pipeline.from_pretrained(str(path), transformer=None, torch_dtype=DTYPE, local_files_only=True)
    if pipe.config.is_distilled or tuple(pipe.text_encoder_select_layers) != tuple(range(2, 36, 3)):
        raise RuntimeError("unexpected raw checkpoint architecture")
    pipe.text_encoder.requires_grad_(False).eval().to("cuda")
    pipe.vae.requires_grad_(False).eval().to("cuda")
    if any(p.dtype != DTYPE for module in (pipe.text_encoder, pipe.vae) for p in module.parameters()):
        raise RuntimeError("unexpected non-bf16 text encoder or vae weights")
    mu = torch.tensor(pipe.vae.config.latents_mean, device="cuda", dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std, device="cuda", dtype=torch.float32).view_as(mu)

    def encode(images: list[Any], size: int) -> Tensor:
        """Encode normalized VAE posterior modes using native image packing."""
        pixels = pipe.image_processor.preprocess(images, height=size, width=size).to("cuda", DTYPE).unsqueeze(2)
        modes = pipe.vae.encode(pixels).latent_dist.mode()
        z = ((modes.float() - mu) / std).to(DTYPE)[:, :, 0]
        return pipe._pack_latents(z, *z.shape)

    negative, mask = pipe.get_text_hidden_states("", cfg.text_max_length, "cuda")
    negative = negative[mask]
    save_features(folder / "negative.pt", {"text": negative})
    caption_lengths = []
    rows = list(data.metadata.values())
    revision = data.phase1["dataset_revision"]
    for start in range(0, len(rows), batch):
        group = rows[start:start + batch]
        images = [picture(row, revision) for row in group]
        if any(image.size != (cfg.resolution, cfg.resolution) for image in images):
            raise ValueError("unexpected source image dimensions")
        target = encode(images, cfg.resolution)
        ref = encode(images, cfg.reference_resolution)
        taps, masks = pipe.get_text_hidden_states([row["caption_qwen3vl"] for row in group],
                                                  cfg.text_max_length, "cuda")
        if target.shape[1:] != (2304, 64) or ref.shape[1:] != (1024, 64) or taps.shape[-2:] != (12, 2560):
            raise RuntimeError("unexpected packed cache dimensions")
        if any(x.dtype != DTYPE or not x.isfinite().all() for x in (target, ref, taps)):
            raise RuntimeError("invalid bf16 cached feature")
        for row, z0_target, z0_ref, text, valid in zip(group, target, ref, taps, masks, strict=True):
            text = text[valid]
            caption_lengths.append(len(text))
            save_features(folder / f"{row['image_id']}.pt",
                          dict(z0_target=z0_target, z0_ref512=z0_ref, text=text))
        if start % 32 == 0 or start + batch >= len(rows):
            log(f"prep {min(start + batch, len(rows))}/{len(rows)}")
    report = dict(images=len(rows), dtype="bf16", target_shape=[2304, 64], ref_shape=[1024, 64],
                  text_shape=[12, 2560], max_caption_tokens=max(caption_lengths), negative_tokens=len(negative))
    del pipe
    return report


class Adapters(nn.Module):
    """Hold FP32 LoRA masters separately from the untouched native DiT."""

    def __init__(self, net: nn.Module, cfg: Config) -> None:
        super().__init__()
        self.gain = cfg.alpha / cfg.rank
        self.weights = nn.ParameterList()
        rng = torch.Generator(device="cuda").manual_seed(cfg.seed)
        for block in net.transformer_blocks:
            for name in TARGETS:
                layer = block.attn.get_submodule(name)
                down = torch.empty(cfg.rank, layer.in_features, device="cuda", dtype=torch.float32)
                up = torch.zeros(layer.out_features, cfg.rank, device="cuda", dtype=torch.float32)
                nn.init.kaiming_uniform_(down, a=5**0.5, generator=rng)
                self.weights.extend((nn.Parameter(down), nn.Parameter(up)))

    def block(self, index: int) -> LoRA:
        """Return the q/k/v/o matrices for one block."""
        offset = 8 * index
        q, k, v, o = [(self.weights[i], self.weights[i + 1]) for i in range(offset, offset + 8, 2)]
        return q, k, v, o

    def export(self) -> dict[str, Tensor]:
        """Return standard Diffusers PEFT LoRA keys in original precision."""
        exported = {}
        for block in range(len(self.weights) // 8):
            for name, (down, up) in zip(TARGETS, self.block(block), strict=True):
                prefix = f"transformer.transformer_blocks.{block}.attn.{name}"
                exported[f"{prefix}.lora_A.weight"] = down.detach().cpu().contiguous()
                exported[f"{prefix}.lora_B.weight"] = up.detach().cpu().contiguous()
        return exported


def project(layer: nn.Module, x: Tensor, weights: KV, strength: float) -> Tensor:
    """Add an FP32-master LoRA projection using BF16 matmuls."""
    down, up = weights
    delta = F.linear(F.linear(x, down.to(x.dtype)), up.to(x.dtype))
    return layer(x) + delta * strength


def cached_block(
    block: nn.Module, hidden: Tensor, modulation: Tensor, rope: tuple[Tensor, Tensor],
    weights: LoRA, strength: float, mask: Tensor | None, ref: KV | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Expose post-RoPE KV or append it to the live joint attention keys."""
    from diffusers.models.embeddings import apply_rotary_emb

    attn = block.attn
    shift = modulation.unflatten(-1, (6, -1)) + block.scale_shift_table
    prescale, preshift, pregate, postscale, postshift, postgate = shift.unbind(-2)
    h = (1 + prescale) * block.norm1(hidden) + preshift
    q = attn.norm_q(project(attn.to_q, h, weights[0], strength).unflatten(-1, (attn.num_heads, attn.head_dim)))
    k = attn.norm_k(project(attn.to_k, h, weights[1], strength).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
    v = project(attn.to_v, h, weights[2], strength).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    q = apply_rotary_emb(q, rope, sequence_dim=1)
    k = apply_rotary_emb(k, rope, sequence_dim=1)
    keys, values = (k, v) if ref is None else (torch.cat((k, ref[0]), dim=1), torch.cat((v, ref[1]), dim=1))
    groups = attn.num_heads // attn.num_kv_heads
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), keys.repeat_interleave(groups, dim=2).transpose(1, 2),
        values.repeat_interleave(groups, dim=2).transpose(1, 2), attn_mask=mask,
    ).transpose(1, 2).flatten(2, 3)
    hidden = hidden + pregate * project(attn.to_out[0], out * torch.sigmoid(attn.to_gate(h)), weights[3], strength)
    hidden = hidden + postgate * block.ff((1 + postscale) * block.norm2(hidden) + postshift)
    return hidden, k, v


def block_call(fn: BlockFn, args: tuple[Any, ...], rematerialize: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Recompute activations inside each block during backward."""
    if rematerialize:
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def reference_kv(
    net: nn.Module, adapter: Adapters, ref: Tensor, strength: float, fn: BlockFn, rematerialize: bool,
) -> tuple[KV, ...]:
    """Run only clean reference tokens at t=0 with a separate rotary axis."""
    from krea2_phase1_model import positions

    grid = int(ref.shape[1]**0.5)
    ids = positions(0, grid, ref.device)
    ids[:, 0] = 1
    rope = net.rotary_emb(ids)
    time_embed = net.time_embed(ref.new_zeros(len(ref)), dtype=ref.dtype)
    modulation = net.time_mod_proj(F.gelu(time_embed, approximate="tanh"))
    hidden = net.img_in(ref)
    stored = []
    for index, block in enumerate(net.transformer_blocks):
        args = (block, hidden, modulation, rope, adapter.block(index), strength * adapter.gain, None, None)
        hidden, k, v = block_call(fn, args, rematerialize)
        stored.append((k, v))
    return tuple(stored)


def reference_mask(mask: Tensor, active: Tensor, tokens: int, strength: float) -> Tensor:
    """Gate dropped references and weight their attention mass by strength."""
    if strength == 1:
        ref = active[:, None, None, None].expand(-1, 1, 1, tokens)
        return torch.cat((mask, ref), dim=-1)
    log_strength = torch.full_like(active, strength, dtype=DTYPE).log()
    live = torch.zeros_like(mask, dtype=DTYPE).masked_fill(~mask, -torch.inf)
    prior = log_strength.masked_fill(~active, -torch.inf)[:, None, None, None].expand(-1, 1, 1, tokens)
    return torch.cat((live, prior), dim=-1)


def styled_velocity(
    net: nn.Module, adapter: Adapters, noisy: Tensor, timestep: Tensor, condition: Any,
    cache: tuple[KV, ...] | None, active: Tensor, strength: float, fn: BlockFn = cached_block,
    rematerialize: bool = False,
) -> Tensor:
    """Read the same ref KV at each block, with a strict native bypass."""
    from krea2_phase1_model import predict

    if cache is None or strength == 0:
        return predict(net, noisy, timestep, condition, recompute=rematerialize)
    temb = net.time_embed(timestep, dtype=noisy.dtype)
    modulation = net.time_mod_proj(F.gelu(temb, approximate="tanh"))
    hidden = torch.cat((condition.text, net.img_in(noisy)), dim=1)
    mask = reference_mask(condition.joint_mask, active, cache[0][0].shape[1], strength)
    for index, (block, ref) in enumerate(zip(net.transformer_blocks, cache, strict=True)):
        args = (block, hidden, modulation, condition.rope, adapter.block(index), strength * adapter.gain, mask, ref)
        hidden, _, _ = block_call(fn, args, rematerialize)
    return net.final_layer(hidden[:, condition.text.shape[1]:], temb)


def train_text(texts: list[Tensor], length: int) -> tuple[Tensor, Tensor]:
    """Use one aligned caption shape to contain compiler specialization."""
    padded = torch.stack([F.pad(text, (0, 0, 0, 0, 0, length - len(text))) for text in texts])
    mask = torch.arange(length)[None, :] < torch.tensor([len(text) for text in texts])[:, None]
    return padded.to("cuda"), mask.to("cuda")


def batch_loss(
    net: nn.Module, adapter: Adapters, cfg: Config, mode: TrainMode, fn: BlockFn,
    pairs: list[Row], folder: Path, text_length: int, seed: int,
) -> Tensor:
    """Compute FP32 flow loss from fresh policy reference KV and cached inputs."""
    from krea2_phase1_model import prepare

    targets = [features(folder / f"{row['target_image_id']}.pt") for row in pairs]
    refs = [features(folder / f"{row['ref_image_id']}.pt")["z0_ref512"] for row in pairs]
    clean = torch.stack([row["z0_target"] for row in targets]).to("cuda", torch.float32)
    ref = torch.stack(refs).to("cuda")
    text, mask = train_text([row["text"] for row in targets], text_length)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    t = (torch.randn(len(pairs), device="cuda", generator=rng) * cfg.logit_std + cfg.logit_mean).sigmoid()
    noise = torch.randn(clean.shape, device="cuda", generator=rng)
    active = torch.rand(len(pairs), device="cuda", generator=rng) >= cfg.reference_dropout
    noisy = torch.lerp(clean, noise, t[:, None, None]).to(DTYPE)
    condition = prepare(net, text, mask, cfg.resolution // 16)
    with nullcontext() if mode.differentiable_ref else torch.no_grad():
        cache = reference_kv(net, adapter, ref, 1.0, fn, mode.differentiable_ref)
    predicted = styled_velocity(net, adapter, noisy, t.to(DTYPE), condition, cache, active, 1.0, fn, True)
    return F.mse_loss(predicted.float(), noise - clean)


@torch.inference_mode()
def verify_bypass(net: nn.Module, adapter: Adapters, cfg: Config, row: Row, folder: Path) -> Row:
    """Compare both bypasses against the untouched official DiT forward."""
    from krea2_phase1_model import pad_text, positions, prepare

    base = features(folder / f"{row['target_image_id']}.pt")
    ref = features(folder / f"{row['ref_image_id']}.pt")["z0_ref512"][None].cuda()
    rng = torch.Generator(device="cuda").manual_seed(row["seed"])
    x = torch.randn((1, *base["z0_target"].shape), device="cuda", dtype=DTYPE, generator=rng)
    t = x.new_tensor([0.65])
    text, mask = pad_text([base["text"]])
    grid = cfg.resolution // 16
    cond = prepare(net, text, mask, grid)
    reference = reference_kv(net, adapter, ref, 1.0, cached_block, False)
    expected = net(x, text, t, positions(text.shape[1], grid, x.device), encoder_attention_mask=mask).sample
    active = torch.ones(1, device="cuda", dtype=torch.bool)
    outputs = dict(scale_zero=torch.equal(expected, styled_velocity(net, adapter, x, t, cond, reference, active, 0.0)),
                   ref_none=torch.equal(expected, styled_velocity(net, adapter, x, t, cond, None, active, 1.0)))
    if not all(outputs.values()):
        raise RuntimeError(f"stock krea-2-raw bitwise parity failure: {outputs}")
    return outputs


def finite_gradient_norm(adapter: Adapters) -> float:
    """Check finite optimizer gradients and return their FP32 total norm."""
    grads = [p.grad for p in adapter.parameters() if p.grad is not None]
    if len(grads) != len(adapter.weights):
        raise RuntimeError(f"incomplete lora gradients: {len(grads)}/{len(adapter.weights)}")
    norm = float(torch.nn.utils.get_total_norm(grads, norm_type=2, error_if_nonfinite=True, foreach=True))
    if norm == 0:
        raise RuntimeError("zero lora gradient norm")
    return norm


def fit(
    net: nn.Module, data: Inputs, cfg: Config, mode: TrainMode, fn: BlockFn, folder: Path, text_length: int,
    cap: float, steps: int, publish: Callable[[Adapters, int, Row], None] | None = None,
) -> tuple[Adapters, Row]:
    """Run an isolated smoke fit or production fit from a fresh initialization."""
    torch.cuda.reset_peak_memory_stats()
    adapter = Adapters(net, cfg)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    accumulation = cfg.eff_batch // mode.microbatch
    if accumulation * mode.microbatch != cfg.eff_batch:
        raise ValueError("microbatch must divide the effective batch")
    history, step_times = [], []
    smoke = publish is None
    if not smoke:
        log(f"start train {steps} optimizer steps, mode {asdict(mode)}")
    for step in range(1, steps + 1):
        tic = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(step, cfg)
        optimizer.param_groups[0]["lr"] = lr
        loss_sum = torch.zeros((), device="cuda", dtype=torch.float32)
        for micro in range(accumulation):
            seed = cfg.seed + (step - 1) * accumulation + micro
            pairs = Random(seed).choices(data.train, k=mode.microbatch)
            loss = batch_loss(net, adapter, cfg, mode, fn, pairs, folder, text_length, seed) / accumulation
            loss.backward()
            loss_sum += loss.detach()
        norm = finite_gradient_norm(adapter)
        loss_float = float(loss_sum)
        if not isfinite(loss_float):
            raise RuntimeError("non-finite flow loss")
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - tic
        step_times.append(elapsed)
        peak = memory()
        if peak["reserved_plus_external_gib"] >= cap:
            raise MemoryError(f"peak gpu reservation exceeds {cap:.1f} gib: {peak}")
        row = dict(step=step, loss=loss_float, grad_norm=norm, lr=lr, optimizer_s=elapsed, peak=peak)
        if smoke or step % 25 == 0:
            history.append(row)
            prefix = "smoke" if smoke else "train"
            log(f"{prefix} step {step} loss {loss_float:.5f} grad {norm:.5f} "
                f"time {elapsed:.2f}s peak {peak['reserved_plus_external_gib']:.2f} gib")
        if publish is not None and (step % 500 == 0 or step == steps):
            publish(adapter, step, dict(last=row, history=history, mode=asdict(mode)))
    return adapter, dict(steps=steps, trainable_parameters=sum(p.numel() for p in adapter.parameters()),
                         history=history, peak=memory(), optimizer_s=sum(step_times),
                         steady_optimizer_s=mean(step_times[1:] or step_times))


def select_mode(
    net: nn.Module, data: Inputs, cfg: Config, folder: Path, text_length: int, batch: int, cap: float,
) -> tuple[TrainMode, BlockFn, Row]:
    """Prefer differentiable reference caches, with verified eager and detached fallbacks."""
    attempts = []
    for differentiable in (True, False):
        for compile_blocks in (True, False):
            mode = TrainMode(batch, differentiable, compile_blocks)
            fn = torch.compile(cached_block, fullgraph=True, dynamic=False) if compile_blocks else cached_block
            log(f"start smoke {asdict(mode)}")
            adapter = None
            try:
                adapter, report = fit(net, data, cfg, mode, fn, folder, text_length, cap, cfg.smoke_steps)
                # Nonzero fitted adapters make the bypass test sensitive to accidental application.
                parity = verify_bypass(net, adapter, cfg, data.evaluation[0], folder)
                report["peak"] = memory()
                if report["peak"]["reserved_plus_external_gib"] >= cap:
                    raise MemoryError(f"smoke parity exceeds {cap:.1f} gib: {report['peak']}")
            except (torch.cuda.OutOfMemoryError, MemoryError) as error:
                failure = "memory"
                message = str(error).splitlines()[0]
            except Exception as error:
                compiler_modules = ("torch._dynamo", "torch._inductor", "triton.")
                if not compile_blocks or not type(error).__module__.startswith(compiler_modules):
                    raise
                failure = "compiler"
                message = str(error).splitlines()[0]
            else:
                del adapter
                release_cuda()
                return mode, fn, report | dict(attempts=attempts, bitwise_stock_velocity=parity, mode=asdict(mode))
            attempts.append(dict(mode=asdict(mode), failure=failure, error=message))
            log(f"smoke {failure}: {message}")
            del adapter
            release_cuda()
            if compile_blocks:
                torch._dynamo.reset()
    raise RuntimeError(f"no smoke configuration fit within the vram limit: {attempts}")


@torch.inference_mode()
def sample(
    pipe: Any, adapter: Adapters, text: Tensor, negative: Tensor, ref: Tensor,
    seed: int, cfg: Config, strength: float, steps: int,
) -> Any:
    """Sample with Phase 1 Euler/CFG settings and reuse each ref cache for the entire trajectory."""
    import numpy as np
    from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift, retrieve_timesteps
    from krea2_phase1_model import pad_text, predict, prepare

    net = pipe.transformer
    grid = cfg.resolution // (pipe.vae_scale_factor * pipe.patch_size)
    positive, mask = pad_text([text])
    neg_text, neg_mask = pad_text([negative])
    cond = prepare(net, positive, mask, grid)
    uncond = prepare(net, neg_text, neg_mask, grid)
    cache = reference_kv(net, adapter, ref[None].cuda(), strength, cached_block, False) if strength else None
    active = torch.ones(1, device="cuda", dtype=torch.bool)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    channels = net.config.in_channels // pipe.patch_size**2
    size = cfg.resolution
    latents = pipe.prepare_latents(1, channels, size, size, DTYPE, positive.device, rng)
    scheduler = pipe.scheduler
    scfg = scheduler.config
    mu = calculate_shift(latents.shape[1], scfg.base_image_seq_len, scfg.max_image_seq_len,
                         scfg.base_shift, scfg.max_shift)
    sigmas = np.linspace(1.0, 1 / steps, steps)
    timesteps, _ = retrieve_timesteps(scheduler, steps, positive.device, sigmas=sigmas, mu=mu)
    scheduler.set_begin_index(0)
    for t in timesteps:
        timestep = (t / scfg.num_train_timesteps).expand(1).to(DTYPE)
        pos = styled_velocity(net, adapter, latents, timestep, cond, cache, active, strength)
        neg = predict(net, latents, timestep, uncond)
        latents = scheduler.step(pos + cfg.guidance * (pos - neg), t, latents, return_dict=False)[0]
    z = pipe._unpack_latents(latents, size, size).to(pipe.vae.dtype)
    mu = z.new_tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1)
    inv_std = 1.0 / z.new_tensor(pipe.vae.config.latents_std).view_as(mu)
    pixels = pipe.vae.decode(z / inv_std + mu, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(pixels, output_type="pil")[0]


def render(
    net: nn.Module, adapter: Adapters, path: Path, cfg: Config, data: Inputs, folder: Path, out: Path,
) -> list[Row]:
    """Warm up the native and styled paths and render the matched A/B and dial cases."""
    from diffusers import Krea2Pipeline

    pipe = Krea2Pipeline.from_pretrained(str(path), transformer=net, text_encoder=None, tokenizer=None,
                                        torch_dtype=DTYPE, local_files_only=True)
    pipe.vae.eval().requires_grad_(False).to("cuda")
    if any(p.dtype != DTYPE for p in pipe.vae.parameters()):
        raise RuntimeError("unexpected non-bf16 vae weights")
    negative = features(folder / "negative.pt")["text"]
    dial = set(data.phase1["dial_styles"])
    reports = []
    for index, row in enumerate(data.evaluation):
        style = row["style_id"]
        text = features(folder / f"{row['target_image_id']}.pt")["text"]
        ref = features(folder / f"{row['ref_image_id']}.pt")["z0_ref512"]
        if index == 0:
            for scale in (0.0, 0.5, 1.0):
                sample(pipe, adapter, text, negative, ref, row["seed"], cfg, scale, 2)
        for scale in ((1.0, 0.0, 0.5, 1.5) if style in dial else (1.0,)):
            path = Path("renders") / style / f"scale_{scale:.1f}.png"
            destination = out / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            torch.cuda.synchronize()
            tic = time.perf_counter()
            image = sample(pipe, adapter, text, negative, ref, row["seed"], cfg, scale, cfg.inference_steps)
            torch.cuda.synchronize()
            latency = time.perf_counter() - tic
            if image.size != (cfg.resolution, cfg.resolution):
                raise RuntimeError(f"unexpected output size for {style}")
            image.save(destination)
            reports.append(row | dict(arm=STYLE, scale=scale, path=str(path), sha256=digest(destination),
                                      target_caption=data.metadata[row["target_image_id"]]["caption_qwen3vl"],
                                      latency_s=latency))
            log(f"eval {len(reports)}/21 {style} scale {scale:.1f} in {latency:.2f}s")
    return reports


def metrics(rows: list[Row]) -> Row:
    """Average the matched per-image measurements."""
    return {key: mean(row[key] for row in rows) for key in METRICS}


def score(data: Inputs, out: Path, records: list[Row]) -> None:
    """Run the Phase 1 CSD, DINOv2 and CLIP-T judges in FP32."""
    from PIL import Image
    from chameleon.judges import Judges

    references = {row["ref_image_id"]: picture(data.metadata[row["ref_image_id"]], data.phase1["dataset_revision"])
                  for row in data.evaluation}
    with_images = []
    for row in records:
        with Image.open(out / row["path"]) as image:
            with_images.append(image.convert("RGB"))
    positions = {ref: index for index, ref in enumerate(references)}
    judges = Judges()
    ref_csd = judges.embed("csd", list(references.values()), bs=8)
    image_csd = judges.embed("csd", with_images, bs=8)
    dino = judges.embed("dino", list(references.values()) + with_images, bs=8)
    clip = judges.embed("clip", with_images, bs=8)
    clip_text = judges.text([row["target_caption"] for row in records])
    for i, row in enumerate(records):
        j = positions[row["ref_image_id"]]
        row.update(csd=float(ref_csd[j] @ image_csd[i]), dino_leakage=float(dino[j] @ dino[len(references) + i]),
                   clip_t=float(clip[i] @ clip_text[i]))


def sheet(path: Path, title: str, columns: list[str], rows: list[tuple[str, list[Any]]]) -> None:
    """Build a labeled row-per-style sheet using Pillow's bundled font."""
    from PIL import Image, ImageDraw, ImageFont

    left, top, tile, gap = 212, 88, 256, 6
    background, ink = "#f3f1ed", "#192837"
    sheet = Image.new("RGB", (left + len(columns) * (tile + gap) + gap, top + len(rows) * (tile + gap)), background)
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 12), title, fill=ink, font=ImageFont.load_default(size=30))
    for index, label in enumerate(columns):
        draw.text((left + index * (tile + gap) + tile // 2, top - 21), label, anchor="mm",
                  fill=ink, font=ImageFont.load_default(size=18))
    font = ImageFont.load_default(size=18)
    for index, (label, images) in enumerate(rows):
        y = top + index * (tile + gap)
        lines = [""]
        for word in label.split():
            line = f"{lines[-1]} {word}".strip()
            if draw.textlength(line, font=font) > left - 28:
                lines.append(word)
            else:
                lines[-1] = line
        draw.multiline_text((14, y + tile // 2 - 11 * len(lines)), "\n".join(lines), fill=ink, font=font, spacing=4)
        for col, image in enumerate(images):
            sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (left + col * (tile + gap), y))
    sheet.save(path, quality=92, subsampling=0)


def assemble(
    data: Inputs, phase1: Path, out: Path, records: list[Row], source: Callable[[Row, str], Any] = picture,
) -> Row:
    """Assemble the requested sheets and the matched comparison and dial metrics."""
    from PIL import Image

    files = {(row["style_id"], row["scale"]): row for row in records}
    dial = data.phase1["dial_styles"]
    coverage = {(row["style_id"], 1.0) for row in data.evaluation} | {(style, scale) for style in dial for scale in SCALES}
    if len(records) != 21 or set(files) != coverage:
        raise ValueError("unexpected render case coverage")

    def open_rgb(path: Path) -> Any:
        """Load one sheet tile and release its file descriptor."""
        with Image.open(path) as image:
            return image.convert("RGB")

    ab_rows, dial_rows, history = [], [], []
    revision = data.phase1["dataset_revision"]
    for case in data.evaluation:
        style, name = case["style_id"], case["style_name"]
        base, slot_b = (data.comparisons[style, arm] for arm in (BASE, SLOT_B))
        history.extend((base, slot_b))
        ref = source(data.metadata[case["ref_image_id"]], revision)
        target = source(data.metadata[case["target_image_id"]], revision)
        ab_rows.append((name, [ref, open_rgb(phase1 / base["path"]), open_rgb(phase1 / slot_b["path"]),
                               open_rgb(out / files[style, 1.0]["path"]), target]))
    for style in dial:
        dial_rows.append((files[style, 1.0]["style_name"], [open_rgb(out / files[style, scale]["path"]) for scale in SCALES]))
    sheet(out / "lora_vs_phase1_sheet.jpg", "Chameleon-K2 held-out style transfer",
          ["Ref Style", "Base", "Phase 1 Slot B", "Style LoRA · KV cache · 512 px", "Target GT"], ab_rows)
    sheet(out / "lora_dial_sheet.jpg", "Chameleon-K2 Style LoRA strength",
          [f"Scale {scale:.1f}" for scale in SCALES], dial_rows)
    ab = history + [row for row in records if row["scale"] == 1.0]
    dial_records = [files[style, scale] for style in dial for scale in SCALES]
    write_json(out / "records.json", {"comparison": ab, "dial": dial_records})
    return dict(metrics={arm: metrics([row for row in ab if row["arm"] == arm]) for arm in (BASE, SLOT_B, STYLE)},
                dial_metrics={str(scale): metrics([files[style, scale] for style in dial]) for scale in SCALES})


def hub_commit(api: Any, out: Path, names: list[str], message: str) -> str:
    """Publish one atomic set of files to the public experiment repo."""
    from huggingface_hub import CommitOperationAdd

    commit = api.create_commit(HUB, repo_type="model", commit_message=message,
                               operations=[CommitOperationAdd(name, out / name) for name in names])
    log(f"pushed {message.lower()} at {commit.oid}")
    return commit.oid


def save_checkpoint(adapter: Adapters, destination: Path, cfg: Config, data: Inputs, step: int) -> None:
    """Write portable FP32 LoRA safetensors with experiment provenance."""
    from safetensors.torch import save_file

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    save_file(adapter.export(), str(tmp), metadata=dict(format="pt", base_model=RAW,
              base_revision=data.phase1["raw_revision"], rank=str(cfg.rank), alpha=str(cfg.alpha),
              kv_cache="true", reference_resolution=str(cfg.reference_resolution), optimizer_step=str(step)))
    tmp.replace(destination)


def run(out: Path, phase1: Path, manifest: Path, cfg: Config) -> None:
    """Execute the entire GPU run with bounded VRAM and in-run Hub persistence."""
    from importlib.metadata import version
    from huggingface_hub import HfApi, hf_hub_download
    from krea2_phase1_model import load_dit

    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"requires a colab bf16 a100, found {gpu.name}")
    total = gpu.total_memory / GIB
    batch = 2 if total >= 75 else 1
    cap = 38.0 if batch == 1 else total - 1
    if batch == 1:
        torch.cuda.set_per_process_memory_fraction(min(37.5 / total, 1.0))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # Verify staged inputs against Hub bytes before accessing any weights.
    data = load_inputs(manifest, phase1, cfg)
    for name in MANIFEST_FILES:
        downloaded = Path(hf_hub_download(DATASET, name, revision=data.phase1["dataset_revision"],
                                          repo_type="dataset", token=False))
        if digest(downloaded) != data.phase1["manifest_sha256"][name]:
            raise ValueError(f"pinned hub manifest differs: {name}")
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=True)
    api.whoami()
    api.create_repo(HUB, private=False, repo_type="model", exist_ok=True)
    if api.model_info(HUB).private:
        api.update_repo_settings(HUB, private=False, repo_type="model")

    record = dict(training=asdict(cfg), provider="Google Colab", gpu=gpu.name, total_gib=total,
                  quantization=None, model_dtype="bfloat16", native_rmsnorm_scale_dtype="float32",
                  lora_master_dtype="float32", lora_forward_dtype="bfloat16", stats_dtype="float32",
                  lora_targets=TARGETS, block_indices=list(range(28)), kv_cache=True, ref_rope_axis0=1,
                  reference_dropout_policy="mask ref KV, keep live LoRA", strength_policy="scale LoRA residual and reference key prior",
                  packages={name: version(name) for name in ("torch", "diffusers", "transformers", "accelerate")},
                  phase1_config_sha256=digest(phase1 / "config.json"), source_sha256=digest(Path(__file__)),
                  latency_scope="batch one, cached VAE/text inputs, includes reference KV, DiT, CFG and VAE decode",
                  **{key: data.phase1[key] for key in ("dataset", "dataset_revision", "raw_model", "raw_revision",
                      "manifest_sha256", "train_filter", "eval_pairs", "dial_styles", "strength_scales", "judges")})
    write_json(out / "config.json", record)
    log(f"start {gpu.name.lower()} {total:.2f} gib, training microbatch {batch}")
    path = pinned_model(data)
    folder = out.parent / "krea2_style_lora_features"
    cached = cache_inputs(path, folder, data, cfg, batch)
    release_cuda()
    write_json(out / "cache.json", cached)
    net = load_dit(path)
    text_length = ((cached["max_caption_tokens"] + 7) // 8) * 8
    mode, fn, smoke = select_mode(net, data, cfg, folder, text_length, batch, cap)
    write_json(out / "smoke.json", smoke)
    record |= dict(mode=asdict(mode), train_text_padding=text_length)
    write_json(out / "config.json", record)

    def publish(adapter: Adapters, step: int, progress: Row) -> None:
        """Persist each checkpoint before doing further GPU work."""
        name = REQUIRED[0] if step == cfg.steps else f"step_{step}/{REQUIRED[0]}"
        save_checkpoint(adapter, out / name, cfg, data, step)
        write_json(out / "training.json", progress)
        hub_commit(api, out, [name, "config.json", "smoke.json", "cache.json", "training.json"], f"Optimizer step {step}")

    adapter, training = fit(net, data, cfg, mode, fn, folder, text_length, cap, cfg.steps, publish)
    publish_summary = dict(status="trained", training=training, smoke=smoke, feature_cache=cached)
    write_json(out / "summary.json", publish_summary)
    del fn
    if mode.compile:
        torch._dynamo.reset()
    for param in adapter.parameters():
        param.grad = None
    release_cuda()
    torch.cuda.reset_peak_memory_stats()
    records = render(net, adapter, path, cfg, data, folder, out)
    eval_peak = memory()
    del net, adapter
    release_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    score(data, out, records)
    result = assemble(data, phase1, out, records)
    write_json(out / "summary.json", publish_summary | result | dict(status="complete", eval_peak=eval_peak))
    (out / "README.md").write_text(
        "---\nbase_model: krea/Krea-2-Raw\nlicense: other\nlicense_name: krea-2-community-license\n"
        "datasets:\n- tensorkelechi/krea2-style-refs\n---\n\n# Chameleon-K2 Style LoRA v1\n\n"
        "Rank-16 Krea-2-Raw attention LoRA trained with a 512-pixel reference input and read-only reference KV "
        "in all 28 blocks. Inference requires a Krea-2-Raw sampler that applies those cached keys and values. "
        "The safetensors file contains the attention projection weights.\n")
    hub_commit(api, out, list(REQUIRED[1:]) + ["README.md"] + [row["path"] for row in records], "Final evaluation")


def main() -> None:
    """Verify inputs locally or execute the guarded GPU worker."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phase1", type=Path, default=PHASE1)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    cfg = Config()
    if args.dry_run:
        data = load_inputs(args.manifest, args.phase1, cfg)
        log(json.dumps(dict(status="dry_run_passed", train_pairs=len(data.train),
                            train_styles=len({row["style_id"] for row in data.train}),
                            eval_seeds=[row["seed"] for row in data.evaluation],
                            verified_phase1_renders=len(data.comparisons), settings=asdict(cfg))))
        return
    if os.environ.get("CHAMELEON_K2_GUARDED") != "1":
        parser.error("launch gpu work through tools/colab_krea2_style_lora.py")
    run(args.output, args.phase1, args.manifest, cfg)


if __name__ == "__main__":
    main()
