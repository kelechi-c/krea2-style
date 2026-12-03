"""BF16 Krea-2-Raw cartridge hooks, matched flow objective and sampler."""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import Any

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import apply_rotary_emb
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

DTYPE = torch.bfloat16
A = "slot_a_painter_gates"
B = "slot_b_pre_txtfusion"


class Cartridge(nn.Module):
    """Project normalized CSD through the shared 64-D style code into eight tokens."""

    def __init__(self, arm: str, seed: int, tap_rms: Tensor | None = None) -> None:
        super().__init__()
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.SiLU(), nn.Linear(256, 64))
            self.token_hidden = nn.Linear(64, 8 * 128)
            if arm == A:
                self.project = nn.Linear(128, 6144, bias=False)
                self.gates = nn.Parameter(torch.tensor([0.1] * 10 + [0.5] * 18))
            elif arm == B:
                self.project = nn.Linear(128, 2 * 2560, bias=False)
                self.gates = nn.Parameter(torch.full((1,), log(0.1 / 0.9)))
                mix = torch.stack((torch.ones(12), torch.linspace(-1, 1, 12)), dim=1)
                self.tap_mix = nn.Parameter(mix[:, :, None].repeat(1, 1, 2560))
                self.register_buffer("tap_rms", torch.ones(12) if tap_rms is None else tap_rms)
            else:
                raise ValueError(f"unknown cartridge {arm}")

    def encode(self, csd: Tensor) -> Tensor:
        """Return the mixable FP32 64-D sref code."""
        return self.encoder(csd.float())

    def forward(self, code: Tensor) -> Tensor:
        """Decode FP32 code to eight BF16 tokens for the requested insertion slot."""
        hidden = F.silu(self.token_hidden(code.float()).unflatten(-1, (8, 128)))
        raw = self.project(hidden)
        if self.arm == B:
            taps = torch.einsum("btrd,lrd->btld", raw.unflatten(-1, (2, 2560)), self.tap_mix)
            rms = taps.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            raw = taps / rms * self.tap_rms[None, None, :, None] * self.gates.sigmoid()
        return raw.to(DTYPE)


@dataclass(frozen=True)
class Prepared:
    """Frozen text projections, masks and optional style context for a forward."""
    text: Tensor
    joint_mask: Tensor
    rope: tuple[Tensor, Tensor]
    painter: Tensor | None = None
    gates: Tensor | None = None


def load_dit(path: Path) -> nn.Module:
    """Load the pinned undistilled DiT in stock BF16 with its native FP32 RMS scales."""
    from diffusers import Krea2Transformer2DModel

    net = Krea2Transformer2DModel.from_pretrained(
        str(path), subfolder="transformer", dtype=DTYPE, device_map={"": "cuda"}, local_files_only=True,
    ).eval().requires_grad_(False)
    if (net.hidden_size, len(net.transformer_blocks), net.config.text_hidden_dim, net.config.num_text_layers
            ) != (6144, 28, 2560, 12):
        raise RuntimeError("unexpected krea 2 raw transformer architecture")
    norms = set(net._keep_in_fp32_modules)
    if getattr(net, "is_quantized", False):
        raise RuntimeError("quantized transformer")
    for name, param in net.named_parameters():
        parent, _, leaf = name.rpartition(".")
        stock_norm = param.dtype == torch.float32 and parent.rsplit(".", 1)[-1] in norms and leaf == "weight"
        if param.device.type != "cuda" or (param.dtype != DTYPE and not stock_norm):
            raise RuntimeError(f"unexpected transformer parameter {name}: {param.device}, {param.dtype}")
    return net


def pad_text(taps: list[Tensor], device: str = "cuda") -> tuple[Tensor, Tensor]:
    """Pack valid text rows to an eight-token-aligned key mask."""
    length = (max(t.size(0) for t in taps) + 7) // 8 * 8
    padded = torch.stack([F.pad(t, (0, 0, 0, 0, 0, length - t.shape[0])) for t in taps])
    mask = torch.arange(length)[None, :] < torch.tensor([t.size(0) for t in taps])[:, None]
    return padded.to(device), mask.to(device)


def positions(text_length: int, grid: int, device: torch.device) -> Tensor:
    """Use the raw pipeline's text-at-origin and image grid rotary coordinates."""
    from diffusers import Krea2Pipeline

    return Krea2Pipeline.prepare_position_ids(text_length, grid, grid, device)


def prepare(
    net: nn.Module, text: Tensor, mask: Tensor, grid: int, cartridge: Cartridge | None = None,
    code: Tensor | None = None, active: Tensor | None = None, scale: float = 1.0,
) -> Prepared:
    """Prepare native conditioning and bypass cartridge arithmetic entirely at zero."""
    painter = gates = None
    if cartridge is not None and scale != 0:
        if code is None or active is None:
            raise ValueError("styled forward needs sref codes and an activation mask")
        style = cartridge(code)
        if cartridge.arm == A:
            painter = style
            gates = cartridge.gates[None, :] * (active[:, None] * scale)
        else:
            text = torch.cat((text, style), dim=1)
            # An attention prior suppresses dormant B keys, including their native
            # projection biases. The learned gate scales the taps inside text fusion.
            prior = torch.full_like(style[:, :, 0, 0], log(0.1 * scale))
            prior = prior.masked_fill(~active[:, None], -torch.inf)
            caption_bias = torch.zeros_like(mask, dtype=DTYPE).masked_fill(~mask, -torch.inf)
            mask = torch.cat((caption_bias, prior), dim=1)
    text_features = net.txt_in(net.text_fusion(text, attention_mask=mask[:, None, None, :]))
    joint_mask = F.pad(mask, (0, grid * grid), value=True if mask.dtype == torch.bool else 0.0)
    rope = net.rotary_emb(positions(text.shape[1], grid, text.device))
    return Prepared(text_features, joint_mask[:, None, None, :], rope, painter, gates)


def painter_block(
    block: nn.Module, x: Tensor, temb: Tensor, rope: tuple[Tensor, Tensor],
    mask: Tensor, tokens: Tensor, gate: Tensor,
) -> Tensor:
    """Add gated read-only K/V attention inside the raw block's attention residual."""
    modulation = temb.unflatten(-1, (6, -1)) + block.scale_shift_table
    prescale, preshift, pregate, postscale, postshift, postgate = modulation.unbind(-2)
    h = (1.0 + prescale) * block.norm1(x) + preshift
    attn = block.attn
    q = attn.norm_q(attn.to_q(h).unflatten(-1, (attn.num_heads, attn.head_dim)))
    k = attn.norm_k(attn.to_k(h).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
    v = attn.to_v(h).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    q = apply_rotary_emb(q, rope, sequence_dim=1)
    k = apply_rotary_emb(k, rope, sequence_dim=1)
    groups = attn.num_heads // attn.num_kv_heads
    main = dispatch_attention_fn(q, k.repeat_interleave(groups, dim=2),
                                 v.repeat_interleave(groups, dim=2), attn_mask=mask)
    # Style keys use origin coordinates, just like the text keys in the joint stream.
    sk = attn.norm_k(attn.to_k(tokens).unflatten(-1, (attn.num_kv_heads, attn.head_dim)))
    sv = attn.to_v(tokens).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    side = dispatch_attention_fn(q, sk.repeat_interleave(groups, dim=2), sv.repeat_interleave(groups, dim=2))
    native_gate = torch.sigmoid(attn.to_gate(h))
    mixed = main.flatten(2, 3) + gate[:, None, None].to(x.dtype) * side.flatten(2, 3)
    x = x + pregate * attn.to_out[0](mixed * native_gate)
    return x + postgate * block.ff((1.0 + postscale) * block.norm2(x) + postshift)


def predict(net: nn.Module, x: Tensor, timestep: Tensor, cond: Prepared, recompute: bool = False) -> Tensor:
    """Evaluate the frozen velocity network, rematerializing blocks for training."""
    temb = net.time_embed(timestep, dtype=x.dtype)
    tmod = net.time_mod_proj(F.gelu(temb, approximate="tanh"))
    hidden = torch.cat((cond.text, net.img_in(x)), dim=1)
    for i, block in enumerate(net.transformer_blocks):
        if cond.painter is None:
            fn, args = block, (hidden, tmod, cond.rope, cond.joint_mask)
        else:
            assert cond.gates is not None
            fn, args = painter_block, (block, hidden, tmod, cond.rope, cond.joint_mask,
                                      cond.painter, cond.gates[:, i])
        if recompute:
            hidden = checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            hidden = fn(*args)
    return net.final_layer(hidden[:, cond.text.shape[1]:], temb)


def batch_loss(
    net: nn.Module, cartridge: Cartridge, pairs: list[dict[str, Any]], cache: dict[str, dict[str, Tensor]],
    cfg: Any, seed: int, training: bool,
) -> Tensor:
    """Compute FP32 flow loss from synchronized draws and cached conditioning."""
    targets = [cache[pair["target_image_id"]] for pair in pairs]
    refs = [cache[pair["ref_image_id"]]["csd"] for pair in pairs]
    clean = torch.stack([record["latent"] for record in targets]).to("cuda", dtype=torch.float32)
    csd = torch.stack(refs).to("cuda")
    text, mask = pad_text([record["text"] for record in targets])
    rng = torch.Generator(device="cuda").manual_seed(seed)
    t = (torch.randn((len(pairs),), generator=rng, device="cuda") * cfg.logit_std + cfg.logit_mean).sigmoid()
    noise = torch.randn(clean.shape, generator=rng, device="cuda")
    active = torch.rand((len(pairs),), generator=rng, device="cuda") >= (cfg.style_dropout if training else 0)
    noisy = torch.lerp(clean, noise, t[:, None, None]).to(DTYPE)
    condition = prepare(net, text, mask, cfg.resolution // 16, cartridge, cartridge.encode(csd), active)
    pred = predict(net, noisy, t.to(DTYPE), condition, recompute=training)
    return F.mse_loss(pred.float(), noise - clean)


def normalization_stats(cache: dict[str, dict[str, Tensor]], ids: set[str]) -> Tensor:
    """Estimate FP32 per-tap RMS from the filtered training targets only."""
    sums = torch.zeros(12)
    count = 0
    for key in sorted(ids):
        text = cache[key]["text"].float()
        sums += text.square().sum(dim=(0, 2))
        count += text.shape[0] * text.shape[2]
    return (sums / count).sqrt()


@torch.inference_mode()
def sample(
    pipe: Any, text: Tensor, negative: Tensor, seed: int, cfg: Any, cartridge: Cartridge | None = None,
    csd: Tensor | None = None, scale: float = 1.0, steps: int | None = None,
) -> Any:
    """Run native Raw CFG/Euler/decoder operations with cached conditioning."""
    import numpy as np
    from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift, retrieve_timesteps

    net = pipe.transformer
    steps = cfg.inference_steps if steps is None else steps
    size = cfg.resolution
    grid = size // (pipe.vae_scale_factor * pipe.patch_size)
    text, mask = pad_text([text])
    negative, neg_mask = pad_text([negative])
    code = cartridge.encode(csd[None].to("cuda")) if cartridge is not None and scale else None
    cond = prepare(net, text, mask, grid, cartridge, code, torch.ones(1, device="cuda", dtype=torch.bool), scale)
    uncond = prepare(net, negative, neg_mask, grid)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    channels = net.config.in_channels // pipe.patch_size**2
    latents = pipe.prepare_latents(1, channels, size, size, DTYPE, text.device, rng)
    scheduler = pipe.scheduler
    sched = scheduler.config
    mu = calculate_shift(latents.shape[1], sched.base_image_seq_len, sched.max_image_seq_len,
                         sched.base_shift, sched.max_shift)
    timesteps, _ = retrieve_timesteps(scheduler, steps, text.device, sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    scheduler.set_begin_index(0)
    for t in timesteps:
        timepoint = (t / sched.num_train_timesteps).expand(1).to(DTYPE)
        pos = predict(net, latents, timepoint, cond)
        neg = predict(net, latents, timepoint, uncond)
        vel = pos + cfg.guidance * (pos - neg)
        latents = scheduler.step(vel, t, latents, return_dict=False)[0]

    z = pipe._unpack_latents(latents, size, size).to(pipe.vae.dtype)
    mean = z.new_tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1)
    inv_std = 1.0 / z.new_tensor(pipe.vae.config.latents_std).view_as(mean)
    pixels = pipe.vae.decode(z / inv_std + mean, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(pixels, output_type="pil")[0]
