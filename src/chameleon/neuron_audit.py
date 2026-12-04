"""zero-training neuron audit maths (numpy only): are single neurons already style-only or content-only?

two-way effect sizes on per-image activations y [n, d] with a style label and a subject label per image:
  eta_style   = share of total variance explained by style after the subject effect is removed
  eta_subject = the same with the roles swapped
(sequential sums of squares of an additive two-factor model; both are fractions of the total variance).
nulls are label permutations (style labels permuted inside each subject, subject labels inside each style), with a
max-statistic over the neurons of a layer so a family-wise error of .01 is reachable with a few hundred permutations.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

MARGIN, DENSITY, ALPHA = 0.15, 0.02, 0.01  # pre-registered in the run config


def codes(labels: Sequence[str]) -> tuple[np.ndarray, int]:
    """Integer code per label and the number of distinct labels."""
    names, index = np.unique(np.asarray(labels), return_inverse=True)
    return index, len(names)


def onehot(index: np.ndarray, k: int) -> np.ndarray:
    """[n, k] float64 indicator matrix."""
    out = np.zeros((len(index), k))
    out[np.arange(len(index)), index] = 1.0
    return out


def basis(m: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Orthonormal basis [n, r] of the column space of m (rank-revealing, fp64)."""
    u, s, _ = np.linalg.svd(m, full_matrices=False)
    return u[:, : int((s > tol * max(s[0], 1e-30)).sum())] if len(s) and s[0] > 0 else u[:, :0]


def centred_design(index: np.ndarray, k: int) -> np.ndarray:
    """Indicator columns with the grand mean removed (so the constant is outside every factor)."""
    d = onehot(index, k)
    return d - d.mean(0)


def extra_basis(target: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the target design's columns after projecting out the other design (fp64)."""
    q = basis(other)
    return basis(target - q @ (q.T @ target))


def explained(q: np.ndarray, y: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Share of each column's total sum of squares inside the span of q (fp32 stats)."""
    return (((q.T.astype(np.float32) @ y) ** 2).sum(0) / total).astype(np.float32)


def prepare(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-centred fp32 copy and each column's total sum of squares (constant columns get inf)."""
    yc = np.asarray(y, dtype=np.float32)
    yc = yc - yc.mean(0, dtype=np.float64).astype(np.float32)
    total = (yc.astype(np.float64) ** 2).sum(0)
    return yc, np.where(total > 1e-20, total, np.inf).astype(np.float32)


def two_way(y: np.ndarray, style: np.ndarray, subject: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(eta_style, eta_subject) per column of y."""
    (s, ks), (c, kc) = (codes(style), codes(subject))
    yc, total = prepare(y)
    ds, dc = centred_design(s, ks), centred_design(c, kc)
    return explained(extra_basis(ds, dc), yc, total), explained(extra_basis(dc, ds), yc, total)


def group_eta(yc: np.ndarray, total: np.ndarray, order: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Eta squared of prepared columns for groups given as a row order, group start offsets and sizes."""
    sums = np.add.reduceat(yc[order], starts, axis=0, dtype=np.float32)
    return ((sums.astype(np.float64) ** 2 / sizes[:, None]).sum(0) / total).astype(np.float32)


def groups(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row order that sorts by label, start offsets and sizes of the groups."""
    index, k = codes(labels)
    order = np.argsort(index, kind="stable")
    sizes = np.bincount(index, minlength=k)
    return order, np.r_[0, np.cumsum(sizes)[:-1]], sizes


def one_way(y: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Eta squared of one grouping per column of y."""
    yc, total = prepare(y)
    return group_eta(yc, total, *groups(labels))


def permute_within(strata: np.ndarray, values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """values shuffled among the rows of each stratum."""
    out = values.copy()
    for s in np.unique(strata):
        rows = np.flatnonzero(strata == s)
        out[rows] = values[rng.permutation(rows)]
    return out


@dataclass(frozen=True)
class Null:
    """Observed effect sizes of one layer and their permutation null (max-statistic and per-neuron)."""

    observed: np.ndarray  # [d]
    null_mean: float  # chance level of a neuron's eta squared
    null_max: np.ndarray  # [B] max over neurons per permutation
    exceed: np.ndarray  # [d] permutations whose max >= the neuron's observed value
    p_adj: np.ndarray  # [d] (1 + exceed) / (B + 1)
    threshold: float  # the (1 - alpha) quantile of null_max


def null_summary(observed: np.ndarray, maxima: np.ndarray, mean_sum: float, count: int, alpha: float = ALPHA) -> Null:
    """Fold permutation maxima into adjusted p-values and the family-wise threshold."""
    exceed = (maxima[None, :] >= observed[:, None]).sum(1)
    return Null(observed, mean_sum / count, maxima, exceed, (1 + exceed) / (len(maxima) + 1),
                float(np.quantile(maxima, 1 - alpha)))


def two_way_null(layers: Mapping[str, np.ndarray], style: np.ndarray, subject: np.ndarray, permutations: int,
                 seed: int = 0, alpha: float = ALPHA) -> dict[str, dict[str, Null]]:
    """Observed two-way eta squared of every layer and the max-statistic permutation nulls of both factors."""
    (si, ks), (ci, kc) = codes(style), codes(subject)
    rng = np.random.default_rng(seed)
    prepared = {name: prepare(y) for name, y in layers.items()}
    ds, dc = centred_design(si, ks), centred_design(ci, kc)
    base = {"style": extra_basis(ds, dc), "subject": extra_basis(dc, ds)}
    obs = {n: {f: explained(base[f], yc, t) for f in base} for n, (yc, t) in prepared.items()}
    maxima = {n: {f: np.zeros(permutations) for f in base} for n in layers}
    sums = {n: dict.fromkeys(base, 0.0) for n in layers}
    for b in range(permutations):
        shuffled = {"style": (permute_within(ci, si, rng), ks, dc), "subject": (permute_within(si, ci, rng), kc, ds)}
        for f, (idx, k, other) in shuffled.items():
            q = extra_basis(centred_design(idx, k), other)
            for n, (yc, t) in prepared.items():
                e = explained(q, yc, t)
                maxima[n][f][b] = e.max()
                sums[n][f] += float(e.mean())
    return {n: {f: null_summary(obs[n][f], maxima[n][f], sums[n][f], permutations, alpha) for f in base}
            for n in layers}


def one_way_null(layers: Mapping[str, np.ndarray], labels: np.ndarray, permutations: int, seed: int = 0,
                 alpha: float = ALPHA) -> dict[str, Null]:
    """Observed one-way eta squared (style only) of every layer and its max-statistic null (rows shuffled)."""
    rng = np.random.default_rng(seed)
    order, starts, sizes = groups(labels)
    prepared = {n: prepare(y) for n, y in layers.items()}
    obs = {n: group_eta(yc, t, order, starts, sizes) for n, (yc, t) in prepared.items()}
    maxima = {n: np.zeros(permutations) for n in layers}
    sums = dict.fromkeys(layers, 0.0)
    for b in range(permutations):
        shuffled = order[rng.permutation(len(order))]  # a random row lands in each sorted slot
        for n, (yc, t) in prepared.items():
            e = group_eta(yc, t, shuffled, starts, sizes)
            maxima[n][b] = e.max()
            sums[n] += float(e.mean())
    return {n: null_summary(obs[n], maxima[n], sums[n], permutations, alpha) for n in layers}


def density(peak: np.ndarray, floor: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    """Share of images on which a neuron is active: |activation| above `fraction` of its own largest |activation|.

    peak / floor are the per-image max and min over image tokens [n, d]; the larger magnitude of the two counts.
    """
    size = np.maximum(np.abs(peak), np.abs(floor)).astype(np.float32)
    return (size >= fraction * size.max(0, keepdims=True)).mean(0)


@dataclass(frozen=True)
class Verdict:
    """Boolean masks over neurons (disjoint)."""

    dead: np.ndarray
    style_clean: np.ndarray
    content_clean: np.ndarray
    mixed: np.ndarray


def classify(dens: np.ndarray, eta_style: np.ndarray, eta_subject: np.ndarray, p_style: np.ndarray,
             p_subject: np.ndarray, alpha: float = ALPHA, margin: float = MARGIN, floor: float = DENSITY,
             shift: tuple[float, float] = (0.0, 0.0)) -> Verdict:
    """Pre-registered split. shift subtracts a chance level from (style, subject) eta squared (the adjusted variant)."""
    s, c = eta_style - shift[0], eta_subject - shift[1]
    alive = dens >= floor
    style_clean = alive & (p_style < alpha) & (s - c >= margin)
    content_clean = alive & (p_subject < alpha) & (c - s >= margin)
    return Verdict(~alive, style_clean, content_clean, alive & ~style_clean & ~content_clean)


def fractions(v: Verdict) -> dict[str, float]:
    """Share of neurons in each class."""
    n = len(v.dead)
    return dict(style_clean=float(v.style_clean.mean()), content_clean=float(v.content_clean.mean()),
                mixed=float(v.mixed.mean()), dead=float(v.dead.mean()), neurons=n)


def random_directions(d: int, count: int, seed: int = 0) -> np.ndarray:
    """[d, count] random unit directions (i.i.d. gaussian columns, normalised)."""
    g = np.random.default_rng(seed).standard_normal((d, count)).astype(np.float32)
    return g / np.linalg.norm(g, axis=0, keepdims=True)


def tail_stats(values: np.ndarray) -> dict[str, float]:
    """Quantiles and excess kurtosis of an eta squared (or margin) distribution."""
    v = np.asarray(values, dtype=np.float64)
    z = (v - v.mean()) / max(v.std(), 1e-12)
    q = np.quantile(v, [0.5, 0.9, 0.99, 0.999])
    return dict(mean=float(v.mean()), median=float(q[0]), q90=float(q[1]), q99=float(q[2]), q999=float(q[3]),
                max=float(v.max()), excess_kurtosis=float((z ** 4).mean() - 3))
