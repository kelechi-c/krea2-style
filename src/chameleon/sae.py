"""top-k sparse autoencoder on krea 2 `txt_in` output tokens (6144-d), with the edit helpers the steering test uses.

x_n = (x - mu) * scale (optionally projected onto the top-R principal subspace and mildly ridge-whitened by
(lam + eps)^(-p) with an exact inverse so decode_delta and edit_tokens keep x_hat + (x - x_hat) = x).
z = relu(topk(W_e (x_n - b_d) + b_e, k)), x_hat = z W_d + b_d with unit-norm decoder rows.
loss = fvu + aux-k (dead latents encode and reconstruct the detached residual, coef 1 / 32).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


class TopKSae(nn.Module):
    """Top-k sae with input normalisation and optional invertible pca-whitening buffers."""

    def __init__(self, d: int, m: int, k: int, proj_dim: int | None = None) -> None:
        super().__init__()
        self.d, self.m, self.k = d, m, k
        self.proj_dim = proj_dim if (proj_dim is not None and proj_dim < d) else None
        d_in = self.proj_dim or d
        self.enc = nn.Linear(d_in, m)
        self.dec = nn.Parameter(self.enc.weight.data.clone())  # [m, d_in]
        self.norm_dec()
        self.enc.weight.data.copy_(self.dec.data)  # tied unit-norm init (W_e = W_d^T in col convention)
        self.enc.bias.data.zero_()
        self.b_d = nn.Parameter(torch.zeros(d_in))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("scale", torch.ones(()))
        if self.proj_dim is not None:
            self.register_buffer("proj", torch.eye(d, d_in))  # [d, d_in] orthonormal basis
            self.register_buffer("w_fwd", torch.ones(d_in))
            self.register_buffer("w_inv", torch.ones(d_in))

    @torch.no_grad()
    def norm_dec(self) -> None:
        """Unit-norm decoder rows."""
        self.dec.data /= self.dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def project_dec_grad(self) -> None:
        """Remove the gradient component parallel to each unit-norm decoder row."""
        if self.dec.grad is not None:
            g, d = self.dec.grad.float(), self.dec.data.float()
            self.dec.grad.copy_((g - (g * d).sum(dim=1, keepdim=True) * d).to(self.dec.grad.dtype))

    def pre(self, xn: torch.Tensor) -> torch.Tensor:
        """Linear pre-activations of normalised input (before relu / top-k)."""
        return self.enc(xn - self.b_d)

    def sparse(self, a: torch.Tensor) -> torch.Tensor:
        """Keep the k largest positive activations per row."""
        v, i = a.topk(self.k, dim=-1)
        return torch.zeros_like(a).scatter_(-1, i, F.relu(v))

    def forward(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalised input -> (reconstruction, codes, pre-activations)."""
        a = self.pre(xn)
        z = self.sparse(a)
        return z @ self.dec + self.b_d, z, a

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        """Raw tokens to the normalised (and optionally pca-whitened) latent input space."""
        xn = (x - self.mu) * self.scale
        if self.proj_dim is not None:
            xn = (xn @ self.proj) * self.w_fwd
        return xn

    def unnormalise(self, xn: torch.Tensor) -> torch.Tensor:
        """Normalised (and optionally pca-whitened) space back to raw token space."""
        if self.proj_dim is not None:
            xn = (xn * self.w_inv) @ self.proj.T
        return xn / self.scale + self.mu

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Sparse codes of raw tokens (fp32 stats)."""
        return self.sparse(self.pre(self.normalise(x.float())))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct raw-space tokens from sparse codes (fp32)."""
        return self.unnormalise(z.float() @ self.dec.float() + self.b_d.float())

    def decode_delta(self, dz: torch.Tensor) -> torch.Tensor:
        """Raw-unit change of the reconstruction for a change dz of the codes (the bias and mean cancel)."""
        dx = dz.float() @ self.dec.float()
        if self.proj_dim is not None:
            dx = (dx * self.w_inv) @ self.proj.T
        return dx / self.scale


@dataclass(frozen=True)
class Losses:
    """One step's loss pieces (fp32)."""

    total: torch.Tensor
    fvu: torch.Tensor
    fired: torch.Tensor
    aux: torch.Tensor


def step_loss(sae: TopKSae, xn: torch.Tensor, dead: torch.Tensor, k_aux: int = 256, coef: float = 1 / 32) -> Losses:
    """fvu plus residual-encoded aux-k for the latents flagged dead (bf16 matmuls, fp32 loss)."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xn.is_cuda):
        rec, z, _ = sae(xn)
    rec_f, z_f = rec.float(), z.float()
    var = ((xn - xn.mean(0)) ** 2).sum(1).mean().clamp_min(1e-8)
    err = xn - rec_f
    fvu = (err ** 2).sum(1).mean() / var
    aux = fvu.new_zeros(())
    if bool(dead.any()):
        dead_idx = dead.nonzero(as_tuple=False).squeeze(1)
        err_d = err.detach()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xn.is_cuda):
            pre_dead = F.linear(err_d, sae.enc.weight[dead_idx], sae.enc.bias[dead_idx])
        v, i = pre_dead.float().topk(min(k_aux, len(dead_idx)), dim=-1)
        z_aux = torch.zeros_like(pre_dead, dtype=torch.float32).scatter_(-1, i, F.relu(v))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xn.is_cuda):
            e_hat = z_aux @ sae.dec[dead_idx]
        aux_denom = (err_d ** 2).sum(1).mean().clamp_min(1e-8)
        aux = ((err_d - e_hat.float()) ** 2).sum(1).mean() / aux_denom
    return Losses(fvu + coef * aux, fvu.detach(), (z_f > 0).any(0), aux.detach())


@torch.no_grad()
def raw_fvu(sae: TopKSae, x_raw: torch.Tensor, chunk: int = 8192) -> tuple[float, float]:
    """Raw-space fvu and dead fraction on a tensor of raw tokens [n, d] in fp32."""
    n = len(x_raw)
    sq_err = 0.0
    sum_x = torch.zeros(sae.d, device=x_raw.device, dtype=torch.float32)
    sum_x2 = 0.0
    fired = torch.zeros(sae.m, device=x_raw.device, dtype=torch.bool)
    for s in range(0, n, chunk):
        xb = x_raw[s:s + chunk].float()
        z = sae.encode(xb)
        rec = sae.decode(z)
        sq_err += float(((xb - rec) ** 2).sum())
        sum_x += xb.sum(0)
        sum_x2 += float((xb ** 2).sum())
        fired |= (z > 0).any(0)
    mean_x = sum_x / float(n)
    tot_var = max(sum_x2 - float((mean_x ** 2).sum()) * float(n), 1e-8)
    return sq_err / tot_var, float(1.0 - fired.float().mean())


@torch.no_grad()
def geometric_median(x: torch.Tensor, steps: int = 10, eps: float = 1e-6) -> torch.Tensor:
    """Weiszfeld geometric median of rows x [n, d] in fp32."""
    x = x.float()
    m = x.mean(0)
    for _ in range(steps):
        w = 1.0 / (x - m).norm(dim=1, keepdim=True).clamp_min(eps)
        m = (w * x).sum(0) / w.sum()
    return m


@torch.no_grad()
def fit_input_stats(sae: TopKSae, x: torch.Tensor, whiten_power: float = 0.25, whiten_eps: float = 1e-3) -> None:
    """Mean, unit-mean-norm scale, optional top-R pca + ridge whitening, and geometric-median decoder bias."""
    x = x.float()
    sae.mu.copy_(x.mean(0))
    sae.scale.copy_(1.0 / (x - sae.mu).norm(dim=1).mean().clamp_min(1e-8))
    if sae.proj_dim is not None:
        xc = (x - sae.mu) * sae.scale
        if xc.is_cuda or xc.shape[1] <= 1024:
            cov = (xc.T @ xc) / float(len(xc))
            evals, evecs = torch.linalg.eigh(cov)
            lam = evals[-sae.proj_dim:].flip(0).clamp_min(0.0)
            u = evecs[:, -sae.proj_dim:].flip(1).contiguous()
        else:
            q = min(xc.shape[0], xc.shape[1], sae.proj_dim + 64)
            _, sv, v = torch.pca_lowrank(xc, q=q, center=False, niter=4)
            u = v[:, :sae.proj_dim].contiguous()
            lam = (sv[:sae.proj_dim] ** 2) / float(len(xc))
        sae.proj.copy_(u)
        w_raw = (lam + whiten_eps).pow(-whiten_power)
        xp = xc @ u
        g_scale = 1.0 / (xp * w_raw).norm(dim=1).mean().clamp_min(1e-8)
        sae.w_fwd.copy_(w_raw * g_scale)
        sae.w_inv.copy_((lam + whiten_eps).pow(whiten_power) / g_scale)
    sae.b_d.copy_(geometric_median(sae.normalise(x)))


@torch.no_grad()
def resample_dead(sae: TopKSae, opt: torch.optim.Optimizer, xn: torch.Tensor, dead: torch.Tensor,
                  max_resample: int | None = None, enc_scale: float = 0.2) -> torch.Tensor:
    """Re-initialise dead latents along high-residual directions with conservative encoder scale and reset Adam moments."""
    idx = dead.nonzero(as_tuple=False).squeeze(1)
    if len(idx) == 0:
        return idx
    if max_resample is not None and len(idx) > max_resample:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:max_resample]]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xn.is_cuda):
        rec, _, _ = sae(xn)
    err = xn.float() - rec.float()
    e2 = (err ** 2).sum(dim=1)
    probs = e2 / e2.sum() if float(e2.sum()) > 1e-12 else torch.full_like(e2, 1.0 / len(e2))
    chosen = torch.multinomial(probs, len(idx), replacement=True)
    dirs = F.normalize(err[chosen], dim=1, eps=1e-8)
    alive = ~dead
    enc_norm = sae.enc.weight.data[alive].float().norm(dim=1).median() if bool(alive.any()) else dirs.new_ones(())
    sae.dec.data[idx] = dirs.to(sae.dec.dtype)
    sae.enc.weight.data[idx] = (dirs * (enc_scale * enc_norm)).to(sae.enc.weight.dtype)
    sae.enc.bias.data[idx] = 0.0
    for param in (sae.dec, sae.enc.weight, sae.enc.bias):
        st = opt.state.get(param)
        if not st:
            continue
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in st:
                st[key][idx] = 0
    return idx


@torch.no_grad()
def edit_tokens(sae: TopKSae, x: torch.Tensor, mean: torch.Tensor, scale_idx: torch.Tensor | None = None,
                scale: float = 1.0, zero_idx: torch.Tensor | None = None) -> torch.Tensor:
    """Edit latents of tokens x [..., d]: zero `zero_idx`, multiply `scale_idx` by `scale`; the error term is kept.

    x is encoded with `mean` added (a code-space offset block is not a token on its own), and only the decoded
    change is added back, so x_hat + (x - x_hat) = x when nothing is edited.
    """
    z = sae.encode(x + mean)
    z2 = z.clone()
    if zero_idx is not None and len(zero_idx):
        z2[..., zero_idx] = 0
    if scale_idx is not None and len(scale_idx):
        z2[..., scale_idx] = z2[..., scale_idx] * scale
    return x + sae.decode_delta(z2 - z).to(x.dtype)
