"""chameleon-k2 `--sref`: a 64-d fisher-debiased linear style space on krea-2-turbo + ostris style-reference lora.

a style is 108 extra tokens in the transformer's text dimension, appended right after the text projection at
rotary position zero (lyra's attachment point). the tokens come from 64 coordinates, seeded by an integer code or
read from a picture through qwen3-vl -> adapted text_fusion -> txt_in. no vae reference latents are used.

two spaces, as lyra has:
  default  orthonormal pca of the per-style mean token blocks. used for integer codes.
  variant  fisher-debiased oblique basis with an image encoder. used to read pictures.
the same integer is a different style in each. sw = 1 is each space's calibrated strength, 0 is off, 2 is double.

the math at the top is pure numpy (fit, codes, blends); torch is imported only by the model functions below.

  python -m chameleon.krea2_sref --space runs/krea2_sref --sref 42 --prompt "a lighthouse" --out a.png
  python -m chameleon.krea2_sref --space runs/krea2_sref --sref 42:0.5 1337:0.5 --sw 1.5 --prompt ... --out b.png
  python -m chameleon.krea2_sref --space runs/krea2_sref --sref-image ref.png --prompt ... --out c.png
  python -m chameleon.krea2_sref --space runs/krea2_sref --sref 1234 --sref-space variant --prompt ... --out d.png
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image

TOKENS, DIM, COORDS = 108, 6144, 64
SUFFIX, PREFIX = 5, 34  # chat tokens that close the prompt; system tokens stripped from the front
SEARCH = 1_000_000
LOOSEN_RAMP = (1.0, 0.5, 0.25)
PICTURE_SIZE = (256, 384)  # width, height
PICTURE = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
           "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\nPicture 1: "
           "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n")
SPACE_FILE, IMAGE_FILE = "krea2_sref_space.npz", "krea2_sref_image.npz"
DEFAULT_FILE = "krea2_sref_default.npz"
LEGACY_PREFIX = "chameleon_sref_"  # spaces written before 2026-12-05 are still read
SPACE_FILES = {"default": DEFAULT_FILE, "variant": SPACE_FILE}
CODE_NORM = 3240.0  # median injected frobenius norm of a code at sw 1 before any probe multiplier (lyra: 6 * 540)
LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
TURBO = "krea/Krea-2-Turbo"
OSTRIS = ("ostris/krea2_turbo_style_reference", "krea2_style_reference.safetensors")


# ---- fit ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pca:
    """Centred data and the eigen-decomposition of its n x n gram matrix (descending)."""

    mean: np.ndarray  # [d] fp32
    centred: np.ndarray  # [n, d] fp32
    values: np.ndarray  # [n] fp64
    vectors: np.ndarray  # [n, n] fp64


@dataclass(frozen=True)
class Fisher:
    """Generalised eigenvectors in the r-d principal coordinates and their activation-pattern dual."""

    r: int
    reg: float
    weights: np.ndarray  # [r, k]
    dual: np.ndarray  # [r, k], weights.T @ dual = I
    values: np.ndarray  # [k] between / regularised within


def inner(a: np.ndarray, b: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """a @ b.T for wide fp32 matrices, accumulated in fp64."""
    out = np.zeros((a.shape[0], b.shape[0]))
    for i in range(0, a.shape[1], chunk):
        out += (a[:, i:i + chunk] @ b[:, i:i + chunk].T).astype(np.float64)
    return out


def pca(x: np.ndarray) -> Pca:
    """Gram-trick principal components of [n, d] fp32 rows."""
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    centred = x - mean
    values, vectors = np.linalg.eigh(inner(centred, centred))
    order = np.argsort(values)[::-1]
    return Pca(mean, centred, np.clip(values[order], 0, None), vectors[:, order])


def principal(p: Pca, r: int) -> np.ndarray:
    """[n, r] training coordinates."""
    return p.vectors[:, :r] * np.sqrt(p.values[:r])


def project(p: Pca, x: np.ndarray, r: int) -> np.ndarray:
    """[m, r] coordinates of new rows in the training principal basis."""
    return inner(x - p.mean, p.centred) @ p.vectors[:, :r] / np.sqrt(p.values[:r])


def centroids(z: np.ndarray, labels: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-label means [c, d], counts [c] and each row's label index [n]."""
    _, index = np.unique(np.asarray(labels), return_inverse=True)
    counts = np.bincount(index)
    means = np.zeros((len(counts), z.shape[1]))
    np.add.at(means, index, z)
    return means / counts[:, None], counts, index


def within_between(z: np.ndarray, labels: Sequence[str]) -> dict[str, float]:
    """Mean squared deviation inside a style vs of style means around the global mean, summed over dimensions."""
    z = np.asarray(z, dtype=np.float64)
    means, counts, index = centroids(z, labels)
    within = float(((z - means[index]) ** 2).sum() / len(z))
    between = float((counts[:, None] * (means - z.mean(0)) ** 2).sum() / len(z))
    return dict(within=within, between=between, within_over_between=within / between,
                between_over_within=between / within)


def fisher(p: Pca, labels: Sequence[str], r: int = 256, reg: float = 0.1, k: int = COORDS) -> Fisher:
    """Solve s_b w = lambda (s_w + reg * tr(s_w) / r * i) w; the dual keeps decoded blocks in the between-style span."""
    r = min(r, len(labels) - 1)
    y = principal(p, r)
    means, counts, index = centroids(y, labels)
    spread = (means - y.mean(0)) * np.sqrt(counts / len(y))[:, None]
    between = spread.T @ spread
    resid = (y - means[index]) / np.sqrt(len(y))
    within = resid.T @ resid
    chol = np.linalg.cholesky(within + reg * np.trace(within) / r * np.eye(r))
    half = np.linalg.solve(chol, np.linalg.solve(chol, between).T)
    values, vectors = np.linalg.eigh((half + half.T) / 2)
    order = np.argsort(values)[::-1][:k]
    weights = np.linalg.solve(chol.T, vectors[:, order])
    weights = weights * np.sign(weights[np.abs(weights).argmax(0), np.arange(k)])
    dual = between @ weights @ np.linalg.inv(weights.T @ between @ weights)
    return Fisher(r, reg, weights, dual, values[order])


@dataclass(frozen=True)
class SrefSpace:
    """A style space: coordinates -> tokens (basis), and optionally tokens -> coordinates (encode, bias)."""

    basis: np.ndarray  # [64, 108 * 6144] fp32
    sd: np.ndarray  # [64]
    gram: np.ndarray  # [64, 64] fp64
    style_size: float
    mean: np.ndarray | None = None  # [108 * 6144]
    encode: np.ndarray | None = None  # [64, 108 * 6144]
    bias: np.ndarray | None = None  # [64]
    anchor: str = "zero"  # "zero": offset only; "mean": add the mean token block (ramped by min(sw, 1))
    strength: float = 1.0  # calibrated multiple of the offset; --sw multiplies it
    loosen: float = 0.0


def build(p: Pca, f: Fisher, labels: Sequence[str]) -> SrefSpace:
    """Materialise the encoder, decoder basis and code scales from a solved fisher problem."""
    scaled = p.vectors[:, :f.r] / np.sqrt(p.values[:f.r])
    encode = (scaled @ f.weights).astype(np.float32).T @ p.centred
    basis = (scaled @ f.dual).astype(np.float32).T @ p.centred
    z = principal(p, f.r) @ f.weights
    means, _, _ = centroids(z, labels)
    basis = basis.astype(np.float16).astype(np.float32)  # stored precision, as lyra's files
    gram = inner(basis, basis)
    size = float(np.sqrt(np.einsum("ci,ij,cj->c", means, gram, means).mean()))
    return SrefSpace(basis, means.std(0).astype(np.float32), gram, size, p.mean, encode,
                     (encode @ p.mean).astype(np.float32))


def style_means(x: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """[styles, d] fp32 mean row of each label, accumulated in fp64 without an fp64 copy of x."""
    names, index = np.unique(np.asarray(labels), return_inverse=True)
    return np.stack([x[index == i].mean(0, dtype=np.float64).astype(np.float32) for i in range(len(names))])


def fit_centroid(x: np.ndarray, labels: Sequence[str]) -> SrefSpace:
    """Orthonormal top-COORDS pca of the style means; sd is the means' spread along each axis (descending)."""
    p = pca(style_means(x, labels))
    n = len(p.centred)
    if n <= COORDS:
        raise ValueError(f"need more than {COORDS} styles, got {n}")
    scaled = (p.vectors[:, :COORDS] / np.sqrt(p.values[:COORDS])).astype(np.float32)
    basis = scaled.T @ p.centred
    basis = basis * np.sign(basis[np.arange(COORDS), np.abs(basis).argmax(1)])[:, None]
    basis = basis.astype(np.float16).astype(np.float32)  # stored precision
    sd = np.sqrt(p.values[:COORDS] / n).astype(np.float32)
    return SrefSpace(basis, sd, inner(basis, basis), float(np.sqrt((sd.astype(np.float64) ** 2).sum())), p.mean)


def calibrate(space: SrefSpace, norm: float = CODE_NORM, codes: int = 1000) -> SrefSpace:
    """Set strength so that the median code of 0..codes-1 injects a block of this frobenius norm at sw 1."""
    median = float(np.median([size_of(space, code_coords(space, c)) for c in range(codes)]))
    return replace(space, strength=norm / median)


def save_space(space: SrefSpace, folder: Path, name: str = "variant") -> None:
    """Write a space's lyra-layout npz, plus the image encoder file if it has one."""
    folder.mkdir(parents=True, exist_ok=True)
    shape = (COORDS, TOKENS, DIM)
    np.savez(folder / SPACE_FILES[name], basis=space.basis.reshape(shape).astype(np.float16), sd=space.sd,
             mean=space.mean.reshape(TOKENS, DIM).astype(np.float32), gram=space.gram, style_size=space.style_size,
             anchor=space.anchor, strength=space.strength, loosen=space.loosen)
    if space.encode is not None:
        np.savez(folder / IMAGE_FILE, encode=space.encode.reshape(shape).astype(np.float32), bias=space.bias,
                 gram=space.gram, style_size=space.style_size)


def space_path(folder: Path, file: str) -> Path:
    """Path of a space file, falling back to its legacy chameleon_sref_* name."""
    path = folder / file
    legacy = folder / file.replace("krea2_sref_", LEGACY_PREFIX, 1)
    return legacy if not path.exists() and legacy.exists() else path


def load_space(folder: Path, name: str = "variant") -> SrefSpace:
    """Read a space written by save_space. a folder without the default file falls back to the variant space."""
    if name == "default" and not space_path(folder, DEFAULT_FILE).exists():
        print(f"no {DEFAULT_FILE} in {folder}; using the variant space for codes", flush=True)
        name = "variant"
    s = np.load(space_path(folder, SPACE_FILES[name]), allow_pickle=False)
    space = SrefSpace(s["basis"].astype(np.float32).reshape(COORDS, -1), s["sd"].astype(np.float32),
                      s["gram"].astype(np.float64), float(s["style_size"]), s["mean"].astype(np.float32).reshape(-1),
                      anchor=str(s["anchor"]), strength=float(s["strength"]), loosen=float(s["loosen"]))
    if name != "variant" or not space_path(folder, IMAGE_FILE).exists():
        return space
    i = np.load(space_path(folder, IMAGE_FILE), allow_pickle=False)
    return replace(space, encode=i["encode"].reshape(COORDS, -1), bias=i["bias"])


# ---- codes, pictures, blends -------------------------------------------------------------------------------------


class StyleBlock(NamedTuple):
    """The [108, 6144] tokens to inject (none = style off) and the early-step prompt loosening."""

    tokens: np.ndarray | None
    loosen: float


class ImageSref(NamedTuple):
    """A picture's style: block, its 64 coordinates, and the closest integer code with its cosine."""

    block: StyleBlock
    z: np.ndarray
    nearest_code: int
    nearest_similarity: float


def code_coords(space: SrefSpace, code: int) -> np.ndarray:
    """The 64 coordinates a whole number stands for."""
    return np.random.default_rng(int(code)).standard_normal(len(space.sd)).astype(np.float32) * space.sd


def size_of(space: SrefSpace, z: np.ndarray) -> float:
    """Frobenius norm of the offset block z @ basis."""
    return float(np.sqrt(z @ space.gram @ z))


def picture_coords(space: SrefSpace, tokens: np.ndarray) -> np.ndarray:
    """Read [108, 6144] picture tokens into coordinates scaled to a typical style's size."""
    z = space.encode @ tokens.reshape(-1).astype(np.float32) - space.bias
    return (z * (space.style_size / size_of(space, z))).astype(np.float32)


def block_from_coords(space: SrefSpace, z: np.ndarray, sw: float = 1.0, loosen: float | None = None) -> StyleBlock:
    """Coordinates to injected tokens. sw multiplies the space's calibrated strength: 1 = calibrated, 0 = off."""
    loosen = space.loosen if loosen is None else loosen
    if sw == 0:
        return StyleBlock(None, 0.0)
    tokens = sw * space.strength * (np.asarray(z, dtype=np.float32) @ space.basis)
    if space.anchor == "mean":
        tokens = tokens + min(sw, 1.0) * space.mean
    return StyleBlock(tokens.reshape(TOKENS, DIM).astype(np.float32), loosen)


def sref_from_code(space: SrefSpace, code: int, sw: float = 1.0, loosen: float | None = None) -> StyleBlock:
    """Deterministic style block of an integer code. pass the "default" space (see load_space) for codes."""
    return block_from_coords(space, code_coords(space, code), sw, loosen)


_noise: dict[int, np.ndarray] = {}


def code_noise(search: int = SEARCH) -> np.ndarray:
    """[search, 64] standard-normal draws of codes 0..search-1, shared by every space."""
    if search not in _noise:
        _noise[search] = np.stack([np.random.default_rng(k).standard_normal(COORDS).astype(np.float32)
                                   for k in range(search)])
    return _noise[search]


def nearest_code(space: SrefSpace, z: np.ndarray, search: int = SEARCH) -> tuple[int, float]:
    """The code whose style points most nearly the way of z (cholesky-whitened cosine), and that cosine."""
    whiten = np.linalg.cholesky(space.gram).T.astype(np.float32)
    codes = (code_noise(search) * space.sd) @ whiten.T
    query = whiten @ np.asarray(z, dtype=np.float32)
    sims = codes @ query / (np.linalg.norm(codes, axis=1) * np.linalg.norm(query))
    best = int(sims.argmax())
    return best, float(sims[best])


def sref_from_tokens(space: SrefSpace, tokens: np.ndarray, sw: float = 1.0, loosen: float | None = None,
                     search: int = SEARCH) -> ImageSref:
    """Style of a picture's tokens, with the nearest code (search 0 skips it)."""
    z = picture_coords(space, tokens)
    code, sim = nearest_code(space, z, search) if search else (-1, float("nan"))
    return ImageSref(block_from_coords(space, z, sw, loosen), z, code, sim)


def sref_from_image(pipe: Any, space: SrefSpace, image: Image.Image, sw: float = 1.0, loosen: float | None = None,
                    search: int = SEARCH) -> ImageSref:
    """Style of a picture. needs the "variant" space (it has the encoder); the nearest code belongs to that space."""
    import torch

    if space.encode is None:
        raise ValueError("this space has no image encoder; load the variant space")
    with torch.inference_mode():
        tokens = style_tokens(pipe.transformer, picture_states(pipe, image)[None])[0].cpu().numpy()
    return sref_from_tokens(space, tokens, sw, loosen, search)


def blend_coords(space: SrefSpace, items: Sequence[tuple[int | np.ndarray, float]],
                 mode: str = "spherical") -> np.ndarray:
    """Weighted mix of codes and/or coordinates of this one space (never mix coordinates read in another space).

    spherical keeps the mixed style's size; linear lets it shrink.
    """
    if mode not in ("linear", "spherical"):
        raise ValueError(f"unknown blend mode: {mode}")
    zs = [code_coords(space, s) if isinstance(s, (int, np.integer)) else np.asarray(s, np.float32) for s, _ in items]
    weights = np.array([w for _, w in items], dtype=np.float64)
    weights /= weights.sum()
    z = sum(w * v for w, v in zip(weights, zs, strict=True)).astype(np.float32)
    if mode == "linear":
        return z
    target = sum(w * size_of(space, v) for w, v in zip(weights, zs, strict=True))
    return (z * (target / size_of(space, z))).astype(np.float32)


def sref_blend(space: SrefSpace, items: Sequence[tuple[int | np.ndarray, float]], sw: float = 1.0,
               loosen: float | None = None, mode: str = "spherical") -> StyleBlock:
    """Style block of a blend of several codes or picture coordinates."""
    return block_from_coords(space, blend_coords(space, items, mode), sw, loosen)


# ---- model -------------------------------------------------------------------------------------------------------


def fast_patch_embed(encoder: Any) -> None:
    """Swap Qwen3-VL's patch Conv3d (kernel == stride) for the same weights as a linear, in place; idempotent.

    on torch 2.9 / cudnn < 9.15 the bf16 Conv3d falls back to aten::slow_conv_dilated3d (~2.6 s per picture on an
    a40). everything else stays the stock hugging face forward, so only this one op changes.
    """
    import math

    import torch

    embed = encoder.visual.patch_embed
    conv = embed.proj
    if not isinstance(conv, torch.nn.Conv3d):
        return
    if (tuple(conv.kernel_size) != tuple(conv.stride) or any(conv.padding) or conv.groups != 1
            or any(d != 1 for d in conv.dilation)):
        raise ValueError("patch embedding is not a plain stride == kernel conv")

    class FlatLinear(torch.nn.Linear):
        """Linear over a flattened [n, c, t, p, p] patch, shaped like the conv's [n, out, 1, 1, 1] output.

        the bias is fused into the matmul (one rounding): on an a40 this matches the stock bf16 conv in 99.96% of
        outputs (max abs diff .004), a separately added bias in only 67% (max .031).
        """

        def forward(self, x: Any) -> Any:
            return super().forward(x.flatten(1))[:, :, None, None, None]

    linear = FlatLinear(conv.in_channels * math.prod(conv.kernel_size), conv.out_channels, bias=conv.bias is not None,
                        device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(conv.weight.reshape(conv.out_channels, -1))
        if conv.bias is not None:
            linear.bias.copy_(conv.bias)
    embed.proj = linear


def picture_states_batch(pipe: Any, inputs: Mapping[str, Any]) -> Any:
    """Batched Qwen3-VL taps [b, 108, 12, 2560] from processor outputs of PICTURE at PICTURE_SIZE (stock forward)."""
    import torch

    encoder = pipe.text_encoder
    fast_patch_embed(encoder)
    moved = {k: v.to(encoder.device, encoder.dtype) if v.is_floating_point() else v.to(encoder.device)
             for k, v in inputs.items()}
    hidden = encoder(**moved, output_hidden_states=True).hidden_states
    states = torch.stack([hidden[i] for i in LAYERS], dim=2)[:, PREFIX:]
    if states.shape[1] != TOKENS:
        raise ValueError(f"expected {TOKENS} picture tokens, got {states.shape[1]}")
    return states


def picture_states(pipe: Any, image: Image.Image) -> Any:
    """Qwen3-VL taps [108, 12, 2560] of a picture in lyra's template, 256x384 lanczos."""
    import torch

    im = image.convert("RGB").resize(PICTURE_SIZE, Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)
    return picture_states_batch(pipe, pipe.vl_processor(text=[PICTURE], images=[pixels], return_tensors="pt",
                                                        do_rescale=False))[0]


def style_tokens(dit: Any, states: Any) -> Any:
    """[b, 108, 12, 2560] taps -> [b, 108, 6144] fp32 post-projection tokens under the dit's current adapters."""
    return dit.txt_in(dit.text_fusion(states.to(dit.dtype), attention_mask=None)).float()


@dataclass(frozen=True)
class Gate:
    """Where the style tokens act: only from step first_step on, and as attention keys only from block first_block on."""

    first_step: int = 0
    first_block: int = 0


@dataclass
class Injection:
    """Per-call sampler state of the injected forward."""

    tokens: Any
    loosen: float
    step: int = 0
    gate: Gate = Gate()


def style_active(gate: Gate, step: int) -> bool:
    """Whether the style tokens join the sequence at this step."""
    return step >= gate.first_step


def loosen_bias(total: int, words: int, loosen: float, step: int) -> np.ndarray | None:
    """Additive key bias [total] that loosens the prompt words in the first steps (none when off), fp64."""
    if not (loosen and step < len(LOOSEN_RAMP) and words > 0):
        return None
    bias = np.zeros(total)
    bias[:words] = -loosen * LOOSEN_RAMP[step]
    return bias


def hide_keys(bias: np.ndarray | None, total: int, start: int, count: int) -> np.ndarray:
    """The bias with keys start..start+count-1 removed from attention (-inf); other entries unchanged."""
    out = np.zeros(total) if bias is None else bias.copy()
    out[start:start + count] = -np.inf
    return out


def block_biases(bias: np.ndarray | None, total: int, start: int, count: int, gate: Gate,
                 blocks: int) -> list[np.ndarray | None]:
    """The key bias each block sees: style keys hidden in blocks below gate.first_block, the plain bias above."""
    if gate.first_block <= 0 or count == 0:
        return [bias] * blocks
    hidden = hide_keys(bias, total, start, count)
    return [hidden if i < gate.first_block else bias for i in range(blocks)]


def sref_forward(dit: Any, state: Injection, hidden_states: Any, encoder_hidden_states: Any, timestep: Any,
                 position_ids: Any, encoder_attention_mask: Any = None, ref_seq_len: int = 0,
                 ref_kv_cache: Any = None, attention_kwargs: Any = None, return_dict: bool = False) -> tuple[Any]:
    """The text-to-image transformer forward with the style tokens joined after the text projection."""
    import torch
    from torch.nn import functional as F

    if ref_seq_len or ref_kv_cache is not None or attention_kwargs or return_dict:
        raise ValueError("sref injection supports plain text-to-image calls only")
    if encoder_attention_mask is not None and not bool(encoder_attention_mask.all()):
        raise ValueError("padded prompts are not supported")
    temb = dit.time_embed(timestep, dtype=hidden_states.dtype)
    modulation = dit.time_mod_proj(F.gelu(temb, approximate="tanh"))
    text = dit.txt_in(dit.text_fusion(encoder_hidden_states, attention_mask=None))
    words = text.shape[1] - SUFFIX
    count = 0
    if state.tokens is not None and style_active(state.gate, state.step):
        block = state.tokens.to(text.device, text.dtype)[None].expand(text.shape[0], -1, -1)
        count = block.shape[1]
        text = torch.cat([text, block], dim=1)
        position_ids = torch.cat([position_ids.new_zeros(count, 3), position_ids])
    hidden = torch.cat([text, dit.img_in(hidden_states)], dim=1)
    rotary = dit.rotary_emb(position_ids)
    total = hidden.shape[1]
    bias = loosen_bias(total, words, state.loosen, state.step)
    biases = block_biases(bias, total, text.shape[1] - count, count, state.gate, len(dit.transformer_blocks))
    masks = {id(b): None if b is None else torch.as_tensor(b).to(hidden)[None, None, None] for b in biases}
    state.step += 1
    for layer, b in zip(dit.transformer_blocks, biases, strict=True):
        hidden = layer(hidden, modulation, rotary, masks[id(b)])
    return (dit.final_layer(hidden[:, text.shape[1]:], temb),)


@contextmanager
def injected(dit: Any, style: StyleBlock, gate: Gate = Gate()) -> Iterator[Injection]:
    """Swap the dit forward for one sampling call (guidance 0: one forward per step)."""
    import torch

    tokens = None if style.tokens is None else torch.from_numpy(style.tokens)
    state = Injection(tokens, style.loosen, gate=gate)
    original = dit.forward
    dit.forward = lambda *args, **kwargs: sref_forward(dit, state, *args, **kwargs)
    try:
        yield state
    finally:
        dit.forward = original


def sample(pipe: Any, embeds: Any, mask: Any, seed: int, style: StyleBlock | None = None, size: int = 768,
           steps: int = 8, gate: Gate = Gate()) -> Image.Image:
    """One seeded guidance-0 render from precomputed prompt taps."""
    import torch

    def run() -> Image.Image:
        return pipe(prompt_embeds=embeds, prompt_embeds_mask=mask, height=size, width=size, num_inference_steps=steps,
                    guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(seed)).images[0]

    with torch.inference_mode():
        if style is None:
            return run()
        with injected(pipe.transformer, style, gate) as state:
            image = run()
        if state.step != steps:
            raise RuntimeError(f"expected {steps} forward calls, got {state.step}")
        return image


def load_pipeline(turbo: str = TURBO, lora: str | None = None, processor: str | None = None,
                  transformer: bool = True) -> Any:
    """The vendored ostris pipeline in bf16 on cuda, optionally with the style lora attached."""
    import torch

    upstream = Path(__file__).resolve().parents[2] / "runs/krea2_textenc/upstream"
    if upstream.is_dir() and str(upstream) not in sys.path:
        sys.path.append(str(upstream))
    from ostris_krea2_edit_pipeline import Krea2OstrisEditPipeline, Krea2Transformer2DModel
    from transformers import AutoProcessor

    pipe = Krea2OstrisEditPipeline.from_pretrained(turbo, transformer=None, torch_dtype=torch.bfloat16)
    if not pipe.config.is_distilled:
        raise RuntimeError("turbo pipeline did not load in distilled mode")
    pipe._vl_processor = AutoProcessor.from_pretrained(processor or pipe.vl_processor_id)
    pipe.text_encoder.to("cuda")
    pipe.vae.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if transformer:
        pipe.transformer = Krea2Transformer2DModel.from_pretrained(
            turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
        if lora is not None:
            pipe.load_lora_weights(lora, weight_name=None if lora.endswith(".safetensors") else OSTRIS[1])
    return pipe


# ---- cli ---------------------------------------------------------------------------------------------------------


def parse_codes(values: Sequence[str]) -> list[tuple[int, float]]:
    """`42` or `42:0.7` entries to (code, weight)."""
    pairs = [v.split(":", 1) for v in values]
    return [(int(p[0]), float(p[1]) if len(p) == 2 else 1.0) for p in pairs]


def main() -> None:
    """Render one prompt under a code, a blend of codes, or a picture's style (needs about 40 gb of vram)."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--space", type=Path, required=True, help="folder with the krea2_sref_*.npz files")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--sref", nargs="+", help="integer code, or several code:weight to blend")
    source.add_argument("--sref-image", type=Path)
    ap.add_argument("--sref-space", choices=tuple(SPACE_FILES), default=None,
                    help="space the codes live in (default: 'default' for --sref; pictures are always 'variant')")
    ap.add_argument("--sw", type=float, default=1.0, help="style dial: 1 = calibrated strength, 0 = off, 2 = double")
    ap.add_argument("--loosen", type=float, default=None)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--turbo", default=TURBO)
    ap.add_argument("--lora", default=OSTRIS[0])
    ap.add_argument("--processor", default=None)
    args = ap.parse_args()
    if args.sref_image and args.sref_space == "default":
        ap.error("--sref-image needs the variant space (the default space has no image encoder)")

    import torch

    space = load_space(args.space, "variant" if args.sref_image else args.sref_space or "default")
    pipe = load_pipeline(args.turbo, args.lora, args.processor)
    with torch.inference_mode():
        if args.sref_image:
            with Image.open(args.sref_image) as im:
                read = sref_from_image(pipe, space, im, args.sw, args.loosen)
            print(f"nearest code {read.nearest_code} in the variant space (similarity {read.nearest_similarity:.3f}); "
                  f"render it with --sref {read.nearest_code} --sref-space variant", flush=True)
            style = read.block
        else:
            items = parse_codes(args.sref)
            style = (sref_from_code(space, items[0][0], args.sw, args.loosen) if len(items) == 1
                     else sref_blend(space, items, args.sw, args.loosen))
        embeds, mask = pipe.encode_prompt(args.prompt, None, 1, 512, torch.device("cuda"))
    sample(pipe, embeds, mask, args.seed, style).save(args.out)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
