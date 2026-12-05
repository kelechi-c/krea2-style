"""top-k sae on krea 2 `txt_in` output tokens (tin_out, [108, 6144] per picture), per image token, then the clean-latent audit.

  stage      pod: models (showcase stage) + inputs, audit files, and cached sae token parts from the public hf cache repo
  extract    pod: pull/assemble cached tokens from hf if present, else stream ~30k pictures -> fp16 memmap (--force to re-extract)
  train      pod: sae d 6144 -> proj 1024 -> m 8192, k 64 on image tokens only (4k-token batches, pca-whitening + residual aux-k), upload sae/ to hf
  analyze    pod: per-latent eta squared (crossed two-way, megastyle and wikiart one-way), permutation nulls, random directions
  atlas      pod: top 30 style-clean and top 30 content-clean latents as 3 x 3 image grids
  upload     pod: upload existing sae outputs in /content/out/sae to hf dataset tensorkelechi/chameleon-krea2-cache under sae/
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from queue import Queue
from time import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import colab_krea2_sref_build as b  # noqa: E402
import colab_krea2_sref_showcase as sh  # noqa: E402
import runpod_krea2_neuron_audit as au  # noqa: E402
from chameleon import neuron_audit as na  # noqa: E402

CACHE_REPO = "tensorkelechi/chameleon-krea2-cache"
CACHE = Path("/content/cache")
OUT = Path("/content/out/sae")
MEGA_REPO, MEGA_SHARDS, MEGA_ROWS = "tencent/MegaStyle-1.4M", (12, 13, 14), 8000
WIKI_REPO, WIKI_SHARDS, WIKI_PER_SHARD = "huggan/wikiart", 72, 72
D, K, PROJ_DIM = 6144, 64, 1024
M = int(os.environ.get("SAE_M", "8192"))  # dictionary size; SAE_M=16384 with SAE_WHITEN=0.35 is the 16k variant
HF_DIR = os.environ.get("SAE_HF_DIR", "sae")  # hf subfolder for trained outputs (token parts always come from sae/)
BATCH_IMAGES, DECODE_THREADS = 32, 8
TRAIN = dict(
    tokens=4096,
    lr=5e-4,
    adam_betas=(0.9, 0.99),
    adam_eps=6.25e-10,
    warmup=200,
    decay_start=0.75,
    min_lr_ratio=0.05,
    epochs=10,
    proj_dim=PROJ_DIM,
    whiten_power=float(os.environ.get("SAE_WHITEN", "0.25")),
    whiten_eps=1e-3,
    k_aux=256,
    aux_coef=1 / 32,
    dead_after=400_000,
    grad_clip=1.0,
    held_fraction=0.05,
    image_tokens_only=True,
)
PERMS_CROSSED, PERMS_ONE_WAY = 500, 200
Row = dict[str, Any]
BAD: set[str] = set()  # pictures that failed to decode (replaced by a grey picture, excluded from training and analysis)


def say(message: str) -> None:
    """Timestamped progress."""
    sh.say(message)


def hf_token() -> str | None:
    """Read the pod hf token file if present."""
    p = Path("/hf/token")
    return p.read_text().strip() if p.exists() else None


def ensure_tokens() -> bool:
    """Ensure tokens.npy and labels.json exist in OUT by pulling and reassembling the hf cache if present."""
    if (OUT / "tokens.npy").exists() and (OUT / "labels.json").exists():
        return True
    parts_dir, labels_src = CACHE / "sae/tokens_parts", CACHE / "sae/labels.json"
    if not (parts_dir.exists() and any(parts_dir.glob("part_*")) and labels_src.exists()):
        from huggingface_hub import snapshot_download

        say(f"pulling cached token parts from {CACHE_REPO}")
        snapshot_download(CACHE_REPO, repo_type="dataset", token=hf_token(), local_dir=CACHE,
                          allow_patterns=["sae/tokens_parts/*", "sae/labels.json", "sae/extract_config.json"])
    parts = sorted(parts_dir.glob("part_*")) if parts_dir.exists() else []
    if not parts or not labels_src.exists():
        return False
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "tokens.npy.tmp"
    say(f"assembling {len(parts)} cached token parts -> {OUT / 'tokens.npy'}")
    with tmp.open("wb") as dst:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, 64 * 1024 * 1024)
    tmp.replace(OUT / "tokens.npy")
    shutil.copy2(labels_src, OUT / "labels.json")
    cfg_src = CACHE / "sae/extract_config.json"
    if cfg_src.exists():
        shutil.copy2(cfg_src, OUT / "extract_config.json")
    lab = json.loads((OUT / "labels.json").read_text())
    arr = np.load(OUT / "tokens.npy", mmap_mode="r")
    expected = (len(lab["key"]), 108, D)
    if tuple(arr.shape) != expected:
        raise ValueError(f"cached tokens shape {arr.shape} != expected {expected}")
    say(f"cached tokens ready {arr.shape}")
    return True


def upload_sae(names: list[str], tag: str) -> None:
    """Upload sae output files in OUT to the public hf cache dataset under sae/ in one commit."""
    token = hf_token()
    files = [OUT / n for n in names if (OUT / n).exists()]
    if not token or not files:
        say(f"skip hf upload ({tag}): token={bool(token)} files={len(files)}")
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    ops = [CommitOperationAdd(path_in_repo=f"{HF_DIR}/{p.name}", path_or_fileobj=str(p)) for p in files]
    info = api.create_commit(repo_id=CACHE_REPO, repo_type="dataset", operations=ops, commit_message=f"[sae] {tag}")
    say(f"uploaded {[p.name for p in files]} to {CACHE_REPO}/{HF_DIR} ({info.oid})")


# ---- stage ---------------------------------------------------------------------------------------------------------


def stage() -> None:
    """Models and judges, crossed images, and the cache repo's inputs, audit files, and cached sae token parts."""
    from huggingface_hub import snapshot_download

    snapshot_download(CACHE_REPO, repo_type="dataset", token=hf_token(), local_dir=CACHE,
                      allow_patterns=["inputs/*", "audit/analysis.*", "audit/labels_crossed.json", "audit/stats_crossed.npz",
                                      "audit/config.json", "audit/space/*", "sae/*"])
    for link, target in (("/content/inputs_audit", CACHE / "inputs/inputs_audit"), ("/content/out/audit", CACHE / "audit")):
        Path(link).parent.mkdir(parents=True, exist_ok=True)
        if not Path(link).exists():
            Path(link).symlink_to(target)
    if "--no-models" in sys.argv:
        rows = au.crossed_rows()
        snapshot_download(b.DATA, revision=b.DATA_REV, allow_patterns=[r["file_name"] for r in rows],
                          token=hf_token(), cache_dir=b.HUB, repo_type="dataset")
        say(f"stage cache + crossed images done ({len(rows)})")
    else:
        au.stage()


# ---- sources -------------------------------------------------------------------------------------------------------


def parquet_rows(repo: str, path: str, rows: int, columns: list[str]) -> list[Row]:
    """The first `rows` rows of a dataset parquet file by range requests."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=Path("/hf/token").read_text().strip())
    out: list[Row] = []
    with fs.open(f"datasets/{repo}/{path}", "rb") as handle:
        for batch in pq.ParquetFile(handle).iter_batches(batch_size=min(rows, 500), columns=columns):
            out += batch.to_pylist()
            if len(out) >= rows:
                break
    return out[:rows]


def safe(key: str, load: Any) -> Any:
    """Loader that returns a grey picture (and records the key) when a file does not decode."""
    from PIL import Image

    def run() -> Any:
        try:
            return load()
        except Exception:  # noqa: BLE001
            BAD.add(key)
            return Image.new("RGB", (256, 384), (128, 128, 128))
    return run


def sources() -> list[Row]:
    """One row per picture: set, key, labels and a loader. crossed first, then megastyle shards, then wikiart."""
    from PIL import Image

    data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
    jobs: list[Row] = [dict(set="crossed", key=r["image_id"], style=r["style_id"], subject=r["subject_id"], artist="",
                            load=safe(r["image_id"], lambda p=data / r["file_name"]: Image.open(p).convert("RGB")))
                       for r in au.crossed_rows()]
    with ThreadPoolExecutor(3) as pool:
        mega = list(pool.map(lambda s: parquet_rows(MEGA_REPO, f"train-{s:05d}.parquet", MEGA_ROWS, ["id", "image"]),
                             MEGA_SHARDS))
    for shard, rows in zip(MEGA_SHARDS, mega, strict=True):
        jobs += [dict(set=f"mega{shard}", key=f"m{shard}_{r['id']}", style=f"m{shard}_{r['id'].split('_')[0]}", subject="",
                      artist="", load=safe(f"m{shard}_{r['id']}", lambda x=r["image"]["bytes"]: Image.open(io.BytesIO(x)).convert("RGB")))
                 for r in rows]
    say(f"megastyle rows {[len(r) for r in mega]}")
    with ThreadPoolExecutor(8) as pool:
        wiki = list(pool.map(lambda s: parquet_rows(
            WIKI_REPO, f"data/train-{s:05d}-of-{WIKI_SHARDS:05d}.parquet", WIKI_PER_SHARD, ["image", "artist"]),
            range(WIKI_SHARDS)))
    for s, rows in enumerate(wiki):
        jobs += [dict(set="wikiart", key=f"w{s}_{i}", style="", subject="", artist=f"w{r['artist']}",
                      load=safe(f"w{s}_{i}", lambda x=r["image"]["bytes"]: Image.open(io.BytesIO(x)).convert("RGB")))
                 for i, r in enumerate(rows)]
    say(f"wikiart rows {sum(len(r) for r in wiki)}")
    return jobs


# ---- extract -------------------------------------------------------------------------------------------------------


def extract() -> None:
    """Pull cached tin_out tokens from hf if present; otherwise stream every picture through the style path once."""
    if "--force" not in sys.argv and ensure_tokens():
        say("using cached tokens; pass --force to re-extract")
        return
    import torch
    from chameleon import krea2_sref as ks

    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_properties(0)
    jobs = sources()
    rng = np.random.default_rng(0)
    held = rng.random(len(jobs)) < TRAIN["held_fraction"]
    pipe, dit = au.load_models()
    mask = au.image_mask(pipe, jobs[0]["load"]())
    args = [a for a in sys.argv[2:] if a != "--force"]
    first = int(args[0]) if args else 0  # resume from this chunk
    tokens = np.lib.format.open_memmap(OUT / "tokens.npy", mode="r+" if first else "w+", dtype=np.float16,
                                       shape=(len(jobs), 108, D))
    chunks = [jobs[i:i + BATCH_IMAGES] for i in range(0, len(jobs), BATCH_IMAGES)]
    begin = time()
    with ThreadPoolExecutor(DECODE_THREADS) as pool, ThreadPoolExecutor(1) as ahead, torch.inference_mode():
        pending = ahead.submit(au.vl_inputs, pipe, [j["load"] for j in chunks[first]], pool)
        for c, chunk in enumerate(chunks):
            if c < first:
                continue
            inputs = pending.result()
            if c + 1 < len(chunks):
                pending = ahead.submit(au.vl_inputs, pipe, [j["load"] for j in chunks[c + 1]], pool)
            out = ks.style_tokens(dit, au.vl_states(pipe, inputs)).half().cpu().numpy()
            tokens[c * BATCH_IMAGES:c * BATCH_IMAGES + len(chunk)] = out
            if c < 3 or c % 40 == 0:
                done = c * BATCH_IMAGES + len(chunk)
                say(f"extract {done}/{len(jobs)} {done / (time() - begin):.1f} img/s")
    tokens.flush()
    sh.write(OUT / "labels.json", dict(
        key=[j["key"] for j in jobs], set=[j["set"] for j in jobs], style=[j["style"] for j in jobs],
        subject=[j["subject"] for j in jobs], artist=[j["artist"] for j in jobs], held=held.tolist(),
        bad=sorted(BAD),
        image_token=mask.tolist()))
    sh.write(OUT / "extract_config.json", dict(
        platform="runpod", gpu=gpu.name, pictures=len(jobs), wall_s=time() - begin, model_revision=sh.TURBO_REV,
        ostris_revision=sh.OSTRIS_REV, processor_revision=sh.PROCESSOR_REV, dataset=b.DATA, dataset_revision=b.DATA_REV,
        megastyle=f"{MEGA_REPO} shards {MEGA_SHARDS} first {MEGA_ROWS} rows each", wikiart=f"{WIKI_REPO} first {WIKI_PER_SHARD} rows of each of {WIKI_SHARDS} shards",
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), packages={n: version(n) for n in ("torch", "transformers", "numpy")}))
    say("extract done")


# ---- train ---------------------------------------------------------------------------------------------------------


def lr_schedule(step: int, steps: int, lr: float, warmup: int, decay_start: float, min_ratio: float) -> float:
    """Linear warmup, constant plateau, then cosine decay to min_ratio * lr."""
    if step <= warmup:
        return lr * (step / max(1, warmup))
    start = int(steps * decay_start)
    if step < start:
        return lr
    prog = (step - start) / max(1, steps - start)
    return lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def prefetch(x_flat: np.ndarray, steps: int, batch: int, seed: int) -> Queue:
    """Background thread yielding epoch-shuffled batches across all training image tokens."""
    queue: Queue = Queue(maxsize=6)
    rng = np.random.default_rng(seed)
    n = len(x_flat)

    def work() -> None:
        perm = rng.permutation(n).astype(np.int32)
        pos = 0
        for _ in range(steps):
            if pos + batch > n:
                perm = rng.permutation(n).astype(np.int32)
                pos = 0
            idx = np.sort(perm[pos:pos + batch])
            pos += batch
            queue.put(np.ascontiguousarray(x_flat[idx]))
        queue.put(None)

    threading.Thread(target=work, daemon=True).start()
    return queue


def train() -> None:
    """Train the sae on image tokens only; log held-out fvu every 250 steps; save sae.pt, curve, and upload to hf."""
    import torch
    from chameleon import sae as S

    if not ensure_tokens():
        raise FileNotFoundError(f"missing {OUT / 'tokens.npy'} and no cached parts in {CACHE_REPO}")
    torch.backends.cuda.matmul.allow_tf32 = True
    lab = json.loads((OUT / "labels.json").read_text())
    bad = np.isin(lab["key"], lab["bad"])
    held = np.asarray(lab["held"])
    mask = np.asarray(lab["image_token"], dtype=bool)
    img_pos = np.flatnonzero(mask) if TRAIN["image_tokens_only"] else np.arange(108)
    x = np.load(OUT / "tokens.npy", mmap_mode="r")
    train_images, held_images = np.flatnonzero(~held & ~bad), np.flatnonzero(held & ~bad)
    say(f"loading {len(train_images)} x {len(img_pos)} training image tokens into ram")
    x_train = np.empty((len(train_images), len(img_pos), D), dtype=np.float16)
    for s in range(0, len(train_images), 512):
        chunk = train_images[s:s + 512]
        x_train[s:s + len(chunk)] = x[chunk][:, img_pos]
    x_train_flat = x_train.reshape(-1, D)
    held_sel = held_images[:: max(1, len(held_images) // 400)]
    held_tokens = torch.from_numpy(np.ascontiguousarray(x[held_sel][:, img_pos].reshape(-1, D))).cuda()
    rng = np.random.default_rng(0)
    sample_idx = np.sort(rng.choice(len(x_train_flat), min(65_536, len(x_train_flat)), replace=False))
    sample = torch.from_numpy(np.ascontiguousarray(x_train_flat[sample_idx])).cuda()
    sae = S.TopKSae(D, M, K, TRAIN["proj_dim"]).cuda()
    S.fit_input_stats(sae, sample, whiten_power=TRAIN["whiten_power"], whiten_eps=TRAIN["whiten_eps"])
    del sample
    opt = torch.optim.Adam(sae.parameters(), lr=TRAIN["lr"], betas=TRAIN["adam_betas"], eps=TRAIN["adam_eps"])
    steps = TRAIN["epochs"] * len(x_train_flat) // TRAIN["tokens"]
    last = torch.zeros(M, device="cuda")
    queue = prefetch(x_train_flat, steps, TRAIN["tokens"], 1)
    curve: list[Row] = []
    begin = time()
    say(f"train {len(train_images)} pictures ({len(x_train_flat):,} tokens), {len(held_images)} held out, "
        f"m={M} k={K} proj={TRAIN['proj_dim']}, {steps} steps")
    for step in range(1, steps + 1):
        raw = queue.get()
        xn = sae.normalise(torch.from_numpy(raw).cuda().float())
        lr = lr_schedule(step, steps, TRAIN["lr"], TRAIN["warmup"], TRAIN["decay_start"], TRAIN["min_lr_ratio"])
        for g in opt.param_groups:
            g["lr"] = lr
        dead = last > TRAIN["dead_after"]
        loss = S.step_loss(sae, xn, dead, TRAIN["k_aux"], TRAIN["aux_coef"])
        last = torch.where(loss.fired, torch.zeros_like(last), last + len(xn))
        opt.zero_grad(set_to_none=True)
        loss.total.backward()
        sae.project_dec_grad()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), TRAIN["grad_clip"])
        opt.step()
        sae.norm_dec()
        if step % 250 == 0 or step == steps:
            with torch.no_grad():
                ht = held_tokens[:65536]
                fv, hd_dead = S.raw_fvu(sae, ht)
                fvw = float(np.mean([float(S.step_loss(sae, sae.normalise(ht[i:i + 8192].float()),
                                                       torch.zeros(M, dtype=torch.bool, device="cuda")).fvu)
                                     for i in range(0, len(ht), 8192)]))
            curve.append(dict(step=step, train_fvu=float(loss.fvu), held_fvu=fv, held_fvu_whiten=fvw,
                              aux_fvu=float(loss.aux), dead=float(dead.float().mean()), held_dead=hd_dead,
                              lr=lr, seconds=time() - begin))
            say(f"step {step}/{steps} train fvu {float(loss.fvu):.4f} held fvu {fv:.4f} (w {fvw:.4f}) "
                f"aux {float(loss.aux):.4f} dead {float(dead.float().mean()):.3f} held_dead {hd_dead:.3f}")
    with torch.no_grad():
        chk = held_tokens[:1024].float()
        noop_max_abs = float((S.edit_tokens(sae, chk, torch.zeros_like(chk)) - chk).abs().max())
    if noop_max_abs > 1e-5:
        raise RuntimeError(f"reconstruction no-op check failed: max abs diff {noop_max_abs}")
    say(f"no-op check ok (max abs {noop_max_abs:.2e})")
    torch.save(dict(sae=sae.state_dict(), d=D, m=M, k=K, proj_dim=TRAIN["proj_dim"], train=TRAIN), OUT / "sae.pt")
    sh.write(OUT / "train_curve.json", dict(curve=curve, config=TRAIN, steps=steps, noop_max_abs=noop_max_abs))
    upload_sae(["sae.pt", "train_curve.json"], "train")


# ---- analyze -------------------------------------------------------------------------------------------------------


def load_sae() -> Any:
    """The trained sae on cuda."""
    import torch
    from chameleon import sae as S

    ck = torch.load(OUT / "sae.pt", map_location="cuda")
    sae = S.TopKSae(ck["d"], ck["m"], ck["k"], ck.get("proj_dim")).cuda()
    sae.load_state_dict(ck["sae"])
    return sae.eval()


def image_stats(sae: Any, x: np.ndarray, idx: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Per picture: mean / max code over image tokens [n, m], mean raw image-token vector [n, d], fired-token counts."""
    import torch

    mask_t = torch.from_numpy(mask).cuda()
    mean, peak, raw, fired = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(idx), 64):
            t = torch.from_numpy(np.ascontiguousarray(x[idx[s:s + 64]])).cuda().float()  # [b, 108, d]
            t_img = t[:, mask_t]
            z = sae.encode(t_img.reshape(-1, t.shape[-1])).reshape(t.shape[0], t_img.shape[1], -1)
            mean.append(z.mean(1).cpu().numpy())
            peak.append(z.amax(1).cpu().numpy())
            fired.append((z > 0).sum(-1).float().mean(1).cpu().numpy())
            raw.append(t_img.mean(1).cpu().numpy())
    return dict(mean=np.concatenate(mean), peak=np.concatenate(peak), raw=np.concatenate(raw), l0=np.concatenate(fired))


def tails(a: np.ndarray, b_: np.ndarray) -> Row:
    """Tail statistics of latents (a) and random directions (b_)."""
    return dict(latents=na.tail_stats(a), random=na.tail_stats(b_))


def analyze() -> None:
    """Held-out reconstruction, density, two-way and one-way eta squared of the latents, nulls and random directions."""
    import torch

    if not ensure_tokens():
        raise FileNotFoundError(f"missing {OUT / 'tokens.npy'} and no cached parts in {CACHE_REPO}")
    lab = json.loads((OUT / "labels.json").read_text())
    bad = np.isin(lab["key"], lab["bad"])
    sets, held = np.where(bad, "bad", np.asarray(lab["set"])), np.asarray(lab["held"]) & ~bad
    mask = np.asarray(lab["image_token"], dtype=bool)
    x = np.load(OUT / "tokens.npy", mmap_mode="r")
    sae = load_sae()
    report: Row = {}
    # held-out reconstruction on image tokens and on the rest
    hi_all = np.flatnonzero(held)
    hi = hi_all[:600]
    with torch.no_grad():
        t_flat = torch.from_numpy(np.ascontiguousarray(x[hi])).cuda().float().reshape(-1, D)
        rec_parts, l0_sum = [], 0.0
        for s in range(0, len(t_flat), 8192):
            z = sae.encode(t_flat[s:s + 8192])
            rec_parts.append(sae.decode(z))
            l0_sum += float((z > 0).sum(-1).float().sum())
        rec = torch.cat(rec_parts)
        flat_mask = torch.from_numpy(np.tile(mask, len(hi))).cuda()
        for name, sel in (("all", slice(None)), ("image", flat_mask), ("rest", ~flat_mask)):
            e, v = t_flat[sel] - rec[sel], t_flat[sel]
            report[f"held_fvu_{name}"] = float((e ** 2).sum() / ((v - v.mean(0)) ** 2).sum())
        report["held_l0"] = l0_sum / len(t_flat)
    fired = torch.zeros(sae.m, dtype=torch.bool, device="cuda")
    img_pos = np.flatnonzero(mask) if TRAIN["image_tokens_only"] else np.arange(108)
    with torch.no_grad():
        for s in range(0, len(hi_all), 100):
            batch_x = torch.from_numpy(np.ascontiguousarray(x[hi_all[s:s + 100]][:, img_pos])).cuda().float().reshape(-1, D)
            fired |= (sae.encode(batch_x) > 0).any(0)
    report["dead_fraction_on_held_out_tokens"] = float(1 - fired.float().mean())
    # crossed set, two-way
    ci = np.flatnonzero(sets == "crossed")
    st = image_stats(sae, x, ci, mask)
    style, subject = np.asarray(lab["style"])[ci], np.asarray(lab["subject"])[ci]
    seen = {s: int((subject == s).sum()) for s in set(subject)}
    keep = np.array([seen[s] >= 2 for s in subject])
    dens = (st["peak"] > 0).mean(0)
    nulls = na.two_way_null({"sae": st["mean"][keep]}, style[keep], subject[keep], PERMS_CROSSED, seed=0, device="cuda")["sae"]
    es, ec = nulls["style"], nulls["subject"]
    v = na.classify(dens, es.observed, ec.observed, es.p_adj, ec.p_adj)
    va = na.classify(dens, es.observed, ec.observed, es.p_adj, ec.p_adj, shift=(es.null_mean, ec.null_mean))
    alive = dens >= na.DENSITY
    # random unit directions of the same space on the same per-image mean image-token vector
    rot = na.random_directions(D, sae.m, seed=10)
    rs, rc = na.two_way(na.rotate(st["raw"][keep], rot, "cuda"), style[keep], subject[keep])
    report["crossed"] = dict(
        pictures=int(len(ci)), two_way_rows=int(keep.sum()), null_mean=dict(style=es.null_mean, subject=ec.null_mean),
        threshold=dict(style=es.threshold, subject=ec.threshold), alive=int(alive.sum()), l0_image_tokens=float(st["l0"].mean()),
        verdict=au.verdict_table(v), verdict_chance_adjusted=au.verdict_table(va),
        eta_style=tails(es.observed[alive], rs), eta_subject=tails(ec.observed[alive], rc),
        margin=tails((es.observed - ec.observed)[alive], rs - rc),
        beyond_threshold=dict(latents_style=float((es.observed[alive] >= es.threshold).mean()),
                              random_style=float((rs >= es.threshold).mean()),
                              latents_subject=float((ec.observed[alive] >= ec.threshold).mean()),
                              random_subject=float((rc >= ec.threshold).mean())),
        neurons_reference="runs/krea2_neuron_audit/analysis.json (tin_out: style-clean 462, content-clean 2189 of 6144)")
    arrays = {"eta_style": es.observed, "eta_subject": ec.observed, "p_style": es.p_adj, "p_subject": ec.p_adj,
              "density": dens, "rand_style": rs, "rand_subject": rc}
    # one-way replications
    for name, label_key, shards in (("megastyle12", "style", ["mega12"]), ("wikiart", "artist", ["wikiart"])):
        idx = np.flatnonzero(np.isin(sets, shards))
        labels = np.asarray(lab[label_key])[idx]
        counts = {s: int((labels == s).sum()) for s in set(labels)}
        ok = np.array([counts[s] >= (8 if name.startswith("mega") else 3) for s in labels])
        idx, labels = idx[ok], labels[ok]
        s2 = image_stats(sae, x, idx, mask)
        d2 = (s2["peak"] > 0).mean(0)
        nl = na.one_way_null({"sae": s2["mean"]}, labels, PERMS_ONE_WAY, seed=1, device="cuda")["sae"]
        rr = na.one_way(na.rotate(s2["raw"], rot, "cuda"), labels)
        a2 = d2 >= na.DENSITY
        sig = a2 & (nl.p_adj < na.ALPHA)
        report[name] = dict(pictures=int(len(idx)), groups=len(set(labels)), null_mean=nl.null_mean, threshold=nl.threshold,
                            alive=int(a2.sum()), significant=int(sig.sum()), eta=tails(nl.observed[a2], rr),
                            beyond_threshold=dict(latents=float((nl.observed[a2] >= nl.threshold).mean()),
                                                  random=float((rr >= nl.threshold).mean())))
        arrays[f"eta_{name}"], arrays[f"p_{name}"], arrays[f"density_{name}"] = nl.observed, nl.p_adj, d2
    np.savez(OUT / "analysis.npz", **arrays)
    sh.write(OUT / "analysis.json", report)
    upload_sae(["analysis.json", "analysis.npz"], "analyze")
    c = report["crossed"]
    say(f"held fvu img {report['held_fvu_image']:.4f} all {report['held_fvu_all']:.4f} dead {report['dead_fraction_on_held_out_tokens']:.3f} l0 {report['held_l0']:.1f}; "
        f"style-clean {c['verdict']['counts']['style_clean']} content-clean {c['verdict']['counts']['content_clean']} "
        f"mixed {c['verdict']['counts']['mixed']} dead {c['verdict']['counts']['dead']}")


# ---- atlas ---------------------------------------------------------------------------------------------------------

ATLAS_NEURONS, ATLAS_TILE, ATLAS_COLUMNS = 30, 112, 6


def atlas() -> None:
    """Top 30 style-clean and content-clean latents (by margin) as 3 x 3 grids of the crossed pictures, plus an md index."""
    from PIL import Image, ImageDraw, ImageFont

    if not ensure_tokens():
        raise FileNotFoundError(f"missing {OUT / 'tokens.npy'} and no cached parts in {CACHE_REPO}")
    lab = json.loads((OUT / "labels.json").read_text())
    ci = np.flatnonzero(np.asarray(lab["set"]) == "crossed")  # crossed images never fail to decode
    z = np.load(OUT / "analysis.npz")
    sae = load_sae()
    mask = np.asarray(lab["image_token"])
    st = image_stats(sae, np.load(OUT / "tokens.npy", mmap_mode="r"), ci, mask)
    rows = {r["image_id"]: r for r in au.crossed_rows()}
    data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
    v = na.classify(z["density"], z["eta_style"], z["eta_subject"], z["p_style"], z["p_subject"])
    margin = z["eta_style"] - z["eta_subject"]
    picks = {"style-clean": np.flatnonzero(v.style_clean)[np.argsort(-margin[v.style_clean])][:ATLAS_NEURONS],
             "content-clean": np.flatnonzero(v.content_clean)[np.argsort(margin[v.content_clean])][:ATLAS_NEURONS]}
    font = ImageFont.load_default(size=13)
    cell, text = 3 * ATLAS_TILE + 8, 34
    per = -(-ATLAS_NEURONS // ATLAS_COLUMNS)
    sheet = Image.new("RGB", (ATLAS_COLUMNS * (cell + 12) + 24, 2 * (per * (cell + text + 12) + 40) + 24), (246, 242, 234))
    draw = ImageDraw.Draw(sheet)
    md = ["# sae latent atlas (tin_out)", "", "grids: the 9 crossed pictures with the largest mean latent activation on image tokens; "
          "label = style_id | subject_id.", ""]
    y0 = 12
    for kind, latents in picks.items():
        draw.text((12, y0), f"top {len(latents)} {kind} latents by margin", font=ImageFont.load_default(size=20), fill=(38, 34, 30))
        md += [f"## {kind}", ""]
        for k, n in enumerate(latents):
            top = np.argsort(-st["mean"][:, n])[:9]
            x0, y1 = 12 + (k % ATLAS_COLUMNS) * (cell + 12), y0 + 34 + (k // ATLAS_COLUMNS) * (cell + text + 12)
            for j, i in enumerate(top):
                with Image.open(data / rows[lab["key"][ci[i]]]["file_name"]) as im:
                    tile = im.convert("RGB").resize((ATLAS_TILE, ATLAS_TILE), Image.Resampling.LANCZOS)
                sheet.paste(tile, (x0 + (j % 3) * (ATLAS_TILE + 4), y1 + (j // 3) * (ATLAS_TILE + 4)))
            draw.text((x0, y1 + cell), f"L{n} eta style {z['eta_style'][n]:.2f} subject {z['eta_subject'][n]:.2f}", font=font, fill=(38, 34, 30))
            draw.text((x0, y1 + cell + 16), f"density {z['density'][n]:.2f}", font=font, fill=(112, 104, 94))
            md.append(f"- L{n} (eta style {z['eta_style'][n]:.3f}, subject {z['eta_subject'][n]:.3f}, density {z['density'][n]:.2f}): "
                      + "; ".join(f"{lab['style'][ci[i]]} | {lab['subject'][ci[i]]}" for i in top))
        md.append("")
        y0 += per * (cell + text + 12) + 40
    sheet.save(OUT / "atlas_sae.jpg", quality=85, optimize=True)
    (OUT / "atlas_sae.md").write_text("\n".join(md) + "\n")
    say(f"atlas written {sheet.size}")
    upload_sae(["atlas_sae.jpg", "atlas_sae.md"], "atlas")


def upload() -> None:
    """Upload all existing sae outputs in OUT to the public hf cache dataset under sae/."""
    upload_sae(["sae.pt", "train_curve.json", "analysis.json", "analysis.npz", "atlas_sae.jpg", "atlas_sae.md"], "outputs")


if __name__ == "__main__":
    {"stage": stage, "extract": extract, "train": train, "analyze": analyze, "atlas": atlas, "upload": upload}[sys.argv[1]]()
