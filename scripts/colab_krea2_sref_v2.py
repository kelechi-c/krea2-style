"""chameleon-k2 --sref v2: orthonormal centroid-pca "default" space for codes and a real --sw sweep, one A100 pass.

lyra renders and metrics are reused from the first run; nothing of lyra's is rendered again. every pick is made on
the vm by a rule fixed here, before any render.

  pack <run>     local: the first run's files the vm needs to check itself, into <run>/inputs_v2
  stage          vm: weights, judges, dataset images (parallel)
  run            vm: features, fit, repro checks, two probes, bench a (if a higher sw wins), bench b, dials, cli
  apply <run>    local: write the picked strengths into the space npz files (the old variant file is kept)
  sheets <run>   local: warm-paper contact sheets
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from statistics import mean
from typing import Any

import colab_krea2_sref_build as b

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/content/out/sref_v2")
EXTRA = Path("/content/inputs_v2")
SCALES = (1.0, 1.4, 1.8)  # multiples of ks.CODE_NORM for random codes
PROBE_CODES = (1024, 271828)  # two of the eight bench b codes: report the other six separately
SWS = (1.0, 1.35, 1.75)  # image sref, multiples of the old calibrated strength
DIAL = (0.0, 0.5, 1.0, 1.5, 2.0)
OLD_STRENGTH = 5.59
CODE_GATE = dict(clip_t_min=0.25, within_dino_max=0.08, diversity_drop_max=0.05)
IMAGE_GATE = dict(dino_max=0.12, clip_t_min=0.24)
S10 = "s10_illuminated_vellum_miniature"
Row = dict[str, Any]


def pack(run: Path) -> None:
    """Small files from the first run: reference stats of its variant space, check renders and unstyled renders."""
    import numpy as np

    out = run / "inputs_v2"
    out.mkdir(exist_ok=True)
    old = run / "space/chameleon_sref_space_v1.npz"
    source = np.load(old if old.exists() else run / "space/chameleon_sref_space.npz")
    np.savez(out / "variant_ref.npz", sd=source["sd"], gram=source["gram"], style_size=source["style_size"],
             mean=source["mean"])
    copyfile(run / "renders/b_chameleon/42__fox.png", out / "v1_42__fox.png")
    copyfile(run / f"renders/a_chameleon/{S10}.png", out / "v1_a_s10.png")
    for key in b.PROMPTS:
        copyfile(run / f"renders/b_lora_only/{key}.png", out / f"lora_only_{key}.png")
    copyfile(run / "summary.json", out / "v1_summary.json")
    print(f"packed {len(list(out.iterdir()))} files")


def stage() -> None:
    """Download everything at once; the dataset is the long pole."""
    from huggingface_hub import hf_hub_download, snapshot_download

    token = Path("/hf/token").read_text().strip()
    train, held, _ = b.splits(b.metadata(b.IN))

    def fetch(repo: str, rev: str | None, patterns: list[str], kind: str = "model") -> None:
        begin = b.time()
        snapshot_download(repo, revision=rev, allow_patterns=patterns, token=token, cache_dir=b.HUB, repo_type=kind,
                          max_workers=16)
        b.say(f"stage {repo} done in {b.time() - begin:.0f}s")

    jobs = [("krea/Krea-2-Turbo", b.TURBO_REV, ["model_index.json", "scheduler/*", "transformer/*"]),
            ("krea/Krea-2-Raw", b.RAW_REV, ["text_encoder/*", "tokenizer/*", "vae/*"]),
            ("Qwen/Qwen3-VL-4B-Instruct", b.PROCESSOR_REV, ["*.json", "merges.txt"]),
            ("tomg-group-umd/CSD-ViT-L", None, ["pytorch_model.bin"]),
            ("facebook/dinov2-base", None, ["*.json", "*.safetensors"]),
            ("openai/clip-vit-large-patch14", None, ["*.json", "*.txt", "model.safetensors"]),
            (b.DATA, b.DATA_REV, [r["file_name"] for r in train + held], "dataset")]
    with ThreadPoolExecutor(len(jobs) + 1) as pool:
        futures = [pool.submit(fetch, *job) for job in jobs]
        futures.append(pool.submit(hf_hub_download, "ostris/krea2_turbo_style_reference",
                                   "krea2_style_reference.safetensors", revision=b.OSTRIS_REV,
                                   local_dir=b.IN / "adapters", token=token))
        for future in futures:
            future.result()
    turbo, raw = b.snapshot("krea/Krea-2-Turbo", b.TURBO_REV), b.snapshot("krea/Krea-2-Raw", b.RAW_REV)
    for name in ("text_encoder", "tokenizer", "vae"):
        if not (turbo / name).exists():
            (turbo / name).symlink_to(raw / name, target_is_directory=True)
    b.say("stage done")


def pick_scale(table: dict[float, Row]) -> tuple[float, dict[str, str]]:
    """Highest within-code csd among scales passing the gates and not collapsing diversity; else 1.0."""
    verdicts, passing, previous = {}, [], None
    for scale in SCALES:
        m = table[scale]
        failed = [name for name, bad in (("clip_t", m["clip_t"] < CODE_GATE["clip_t_min"]),
                                         ("within_dino", m["within_dino"] > CODE_GATE["within_dino_max"]),
                                         ("diversity", previous is not None and previous - m["diversity"]
                                          > CODE_GATE["diversity_drop_max"])) if bad]
        verdicts[str(scale)] = "pass" if not failed else "fails " + ", ".join(failed)
        previous = m["diversity"]
        if not failed:
            passing.append(scale)
    return (max(passing, key=lambda s: table[s]["within_csd"]) if passing else SCALES[0]), verdicts


def pick_sw(table: dict[float, Row]) -> float:
    """A higher sw wins only if it beats 1.0 on csd inside the gates."""
    passing = [s for s in SWS[1:] if table[s]["dino"] <= IMAGE_GATE["dino_max"]
               and table[s]["clip_t"] >= IMAGE_GATE["clip_t_min"] and table[s]["csd"] > table[SWS[0]]["csd"]]
    return max(passing, key=lambda s: table[s]["csd"]) if passing else SWS[0]


def run() -> None:
    """Fit, check, calibrate and render."""
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cuda = torch.device("cuda")
    b.OUT = OUT
    cases = b.read(b.IN / "cases.json")
    train, held, _ = b.splits(b.metadata(b.IN))
    data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
    turbo = str(b.snapshot("krea/Krea-2-Turbo", b.TURBO_REV))
    processor = str(b.snapshot("Qwen/Qwen3-VL-4B-Instruct", b.PROCESSOR_REV))
    lora = str(b.IN / "adapters/krea2_style_reference.safetensors")
    v1 = b.read(EXTRA / "v1_summary.json")
    gpu = torch.cuda.get_device_properties(0)
    shows = {c["name"]: c for c in cases["showcase"]}
    u10, s02 = b.SHOW[0], b.SHOW[2]
    desk, bench = shows[f"{u10}__botanist_desk"], shows[f"{s02}__astronaut_bench"]
    locked = cases["locked12"]
    config: Row = dict(
        platform="colab", gpu=gpu.name, total_gib=gpu.total_memory / 2**30, model="krea/Krea-2-Turbo",
        model_revision=b.TURBO_REV, raw_revision_encoder_vae=b.RAW_REV, ostris_revision=b.OSTRIS_REV,
        processor_revision=b.PROCESSOR_REV, dataset=b.DATA, dataset_revision=b.DATA_REV, dtype="bf16",
        stats_dtype="fp32 (gram accumulated fp64)", resolution=b.SIZE, steps=b.STEPS, guidance_scale=0.0,
        default_fit="orthonormal pca of 219 train-style mean token blocks (883 images), top 64",
        variant_fit="refit of the first run's fisher space, r 300 reg .03", code_norm_1x=ks.CODE_NORM,
        scales=SCALES, probe_codes=PROBE_CODES, sws=SWS, dial=DIAL, code_gate=CODE_GATE, image_gate=IMAGE_GATE,
        codes=b.CODES, prompts=b.PROMPTS,
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        module_sha256=sha256(Path(ks.__file__).read_bytes()).hexdigest(),
        packages={n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "accelerate", "numpy")},
    )
    b.write(OUT / "config_v2.json", config)
    summary: Row = dict(status="running")
    records: dict[str, Row] = {}

    def save() -> None:
        b.write(OUT / "summary_v2.json", summary)
        b.write(OUT / "records_v2.json", records)

    # ---- 1. text encoder work ----
    refs = {s: b.rgb(b.IN / "refs" / f"{s}.png") for s in [c["style"] for c in locked] + [u10, s02]}
    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    if tuple(pipe.text_encoder_select_layers) != ks.LAYERS:
        raise ValueError("layer taps differ")
    states, text = {}, {}
    with torch.inference_mode():
        files = {r["image_id"]: data / r["file_name"] for r in train + held}
        for i, (key, path) in enumerate(files.items()):
            states[key] = ks.picture_states(pipe, b.rgb(path)).cpu()
            if (i + 1) % 300 == 0:
                b.say(f"stage encoded {i + 1}/{len(files)} pictures")
        for style, image in refs.items():
            states[f"ref/{style}"] = ks.picture_states(pipe, image).cpu()
        prompts = {c["name"]: c["caption"] for c in locked + [desk, bench]} | {k: p for k, (p, _) in b.PROMPTS.items()}
        for key, prompt in prompts.items():
            embeds, mask = pipe.encode_prompt(prompt, None, 1, 512, cuda)
            text[key] = (embeds.cpu(), mask.cpu())
    b.say(f"smoke encoded {len(states)} pictures and {len(text)} prompts")
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 2. adapted-manifold features ----
    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights(lora, adapter_name="ostris")
    dit.enable_adapters()

    def features(keys: list[str], batch: int) -> np.ndarray:
        out = np.empty((len(keys), ks.TOKENS * ks.DIM), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(keys), batch):
                stack = torch.stack([states[k] for k in keys[i:i + batch]]).to(cuda)
                out[i:i + batch] = ks.style_tokens(dit, stack).flatten(1).cpu().numpy()
        return out

    labels, held_labels = [r["style_id"] for r in train], [r["style_id"] for r in held]
    x, x_held = features([r["image_id"] for r in train], 8), features([r["image_id"] for r in held], 8)
    ref_x = dict(zip(refs, features([f"ref/{s}" for s in refs], 1), strict=True))
    del states
    gc.collect()
    b.say("smoke features done")

    # ---- 3. the default space, saved and bundled before anything else ----
    unit = ks.fit_centroid(x, labels)
    default = ks.calibrate(unit, ks.CODE_NORM)
    means = ks.style_means(x, labels)
    values = ks.pca(means).values
    del means
    gc.collect()
    top = values[:ks.COORDS]
    z_held = (x_held - unit.mean) @ unit.basis.T
    offsets = x_held - unit.mean
    sizes = [ks.size_of(unit, ks.code_coords(unit, c)) for c in range(1000)]
    packed: set[str] = set()
    ks.save_space(default, OUT / "space", "default")
    summary["default_space"] = dict(
        sd=[float(v) for v in unit.sd], orthonormality_error=float(np.abs(unit.gram - np.eye(ks.COORDS)).max()),
        participation_ratio_top64=float(top.sum() ** 2 / (top ** 2).sum()),
        participation_ratio_all=float(values.sum() ** 2 / (values ** 2).sum()),
        variance_share_top64=float(top.sum() / values.sum()),
        variance_share_cumulative={str(k): float(values[:k].sum() / values.sum()) for k in (1, 4, 8, 15, 30, 64)},
        style_size=unit.style_size, lyra_style_size=540.0, code_norm_median_at_strength_1=float(np.median(sizes)),
        strength_at_1x=default.strength, held_between_within=ks.within_between(z_held, held_labels),
        held_reconstruction_r2=float(1 - ((offsets - z_held @ unit.basis) ** 2).sum() / (offsets ** 2).sum()),
    )
    del offsets
    save()
    b.say(f"probe default fit: style_size {unit.style_size:.1f} strength {default.strength:.3f} "
          f"pr {summary['default_space']['participation_ratio_top64']:.1f}")
    b.bundle("space", packed, space=True)

    # ---- 4. variant refit, checked against the first run ----
    p = ks.pca(x)
    solved = ks.fisher(p, labels, r=v1["fit"]["chosen"]["r"], reg=v1["fit"]["chosen"]["reg"])
    variant = ks.replace(ks.build(p, solved, labels), anchor="zero", strength=OLD_STRENGTH, loosen=0.0)
    ref = np.load(EXTRA / "variant_ref.npz")
    check = dict(
        sd_rel=float(np.abs(variant.sd - ref["sd"]).max() / ref["sd"].max()),
        gram_rel=float(np.abs(variant.gram - ref["gram"]).max() / np.abs(ref["gram"]).max()),
        style_size_rel=float(abs(variant.style_size / float(ref["style_size"]) - 1)),
        mean_rel=float(np.linalg.norm(variant.mean - ref["mean"].reshape(-1)) / np.linalg.norm(ref["mean"])),
    )
    z_f = x_held @ variant.encode.T - variant.bias
    summary["variant_refit"] = check | dict(held_between_within=ks.within_between(z_f, held_labels))
    save()
    b.say(f"probe variant refit {check}")
    if max(check.values()) > 0.02:
        raise RuntimeError("refit does not reproduce the first run's variant space")
    del p, x, x_held
    gc.collect()

    judges = Judges()

    def draw(arm: str, key: str, text_key: str, seed: int, style: Any, extra: Row, on: bool = True) -> Row:
        return b.render(pipe, ks, text[text_key], arm, key, seed, style, on, extra)

    def judged(rows: list[Row]) -> list[Row]:
        scored = b.score(judges, rows, refs)
        records.update({f"{r['arm']}/{r['name']}": r for r in scored})
        return scored

    def from_ref(space: Any, style: str, sw: float) -> Any:
        return ks.block_from_coords(space, ks.picture_coords(space, ref_x[style]), sw)

    def locked_row(c: Row) -> Row:
        return dict(style=c["style"], caption=c["caption"])

    # ---- 5. this session must reproduce the first run ----
    fox_prompt, fox_seed = b.PROMPTS["fox"]
    case10 = next(c for c in locked if c["style"] == S10)
    shots = [(draw("v2_check", "v1_42__fox", "fox", fox_seed, ks.sref_from_code(variant, 42),
                   dict(caption=fox_prompt)), "v1_42__fox.png"),
             (draw("v2_check", "v1_a_s10", case10["name"], case10["seed"], from_ref(variant, S10, 1.0),
                   locked_row(case10)), "v1_a_s10.png")]
    diffs = {}
    for row, name in shots:
        diff = np.abs(np.asarray(b.rgb(OUT / row["path"])).astype(int) - np.asarray(b.rgb(EXTRA / name)).astype(int))
        diffs[name] = dict(max=int(diff.max()), mean=float(diff.mean()))
    old_shot = OUT / "renders/v2_check/old_png_s10.png"
    copyfile(EXTRA / "v1_a_s10.png", old_shot)
    rescored = b.score(judges, [dict(path=str(old_shot.relative_to(OUT)), style=S10, caption=case10["caption"])], refs)
    recorded = v1["bench_a"]["chameleon"]["per_style"][S10]
    judge_diff = {k: abs(rescored[0][k] - recorded[k]) for k in ("csd", "dino", "clip_t")}
    summary["repro"] = dict(renders=diffs, judge_abs_diff=judge_diff)
    save()
    b.say(f"smoke repro {summary['repro']}")
    if max(d["mean"] for d in diffs.values()) > 3 or max(judge_diff.values()) > 0.01:
        raise RuntimeError("session does not reproduce the first run's renders or judge scores")

    # ---- 6. code scale probe ----
    def code_rows(arm: str, space: Any, codes: tuple[int, ...]) -> list[Row]:
        rows = []
        for code in codes:
            style = ks.sref_from_code(space, code)
            rows += [draw(arm, f"{code}__{key}", key, seed, style, dict(caption=prompt, prompt=key, code=code))
                     for key, (prompt, seed) in b.PROMPTS.items()]
        return judged(rows)

    def code_metrics(rows: list[Row], codes: tuple[int, ...]) -> Row:
        every = b.CODES
        b.CODES = codes
        try:
            return b.pairwise(judges, rows)
        finally:
            b.CODES = every

    code_table = {}
    for scale in SCALES:
        space = ks.calibrate(unit, ks.CODE_NORM * scale)
        rows = code_rows(f"probe_default/x{scale:g}", space, PROBE_CODES)
        code_table[scale] = code_metrics(rows, PROBE_CODES) | dict(strength=space.strength)
        m = code_table[scale]
        b.say(f"probe default x{scale:g} within csd {m['within_csd']:.3f} dino {m['within_dino']:.3f} "
              f"clip {m['clip_t']:.3f} diversity {m['diversity']:.3f}")
    scale, verdicts = pick_scale(code_table)
    default = ks.calibrate(unit, ks.CODE_NORM * scale)
    ks.save_space(default, OUT / "space", "default")
    summary["probe_default"] = dict(table={str(k): v for k, v in code_table.items()}, verdicts=verdicts, scale=scale,
                                    norm=ks.CODE_NORM * scale, strength=default.strength)
    save()
    b.say(f"probe default winner x{scale:g} {verdicts}")

    # ---- 7. image sw probe ----
    probe_cases = [c for c in locked if c["style"] in b.PROBE]
    image_table = {}
    for sw in SWS:
        rows = judged([draw(f"probe_variant/sw{sw:g}", c["name"], c["name"], c["seed"],
                            from_ref(variant, c["style"], sw), locked_row(c)) for c in probe_cases])
        image_table[sw] = b.means(rows)
        m = image_table[sw]
        b.say(f"probe variant sw{sw:g} csd {m['csd']:.3f} dino {m['dino']:.3f} clip {m['clip_t']:.3f}")
    sw_probe = pick_sw(image_table)
    summary["probe_variant"] = dict(table={str(k): v for k, v in image_table.items()}, probe_winner=sw_probe,
                                    old_strength=OLD_STRENGTH)
    save()
    b.say(f"probe variant winner sw{sw_probe:g}")
    b.bundle("probe", packed)

    # ---- 8. bench a at the winning sw; adopt only if all 12 and the 8 non-probe styles both improve ----
    adopted = 1.0
    if sw_probe != 1.0:
        rows = judged([draw("a_chameleon_v2", c["name"], c["name"], c["seed"], from_ref(variant, c["style"], sw_probe),
                            locked_row(c)) for c in locked])
        rest = [r for r in rows if r["style"] not in b.PROBE]
        new = dict(sw=sw_probe, all12=b.means(rows), non_probe8=b.means(rest),
                   per_style={r["style"]: {k: r[k] for k in ("csd", "dino", "clip_t", "latency_s")} for r in rows})
        old = v1["bench_a"]["chameleon"]
        good = (new["all12"]["csd"] > old["all12"]["csd"] and new["non_probe8"]["csd"] > old["non_probe8"]["csd"]
                and new["all12"]["dino"] <= IMAGE_GATE["dino_max"]
                and new["all12"]["clip_t"] >= IMAGE_GATE["clip_t_min"])
        adopted = sw_probe if good else 1.0
        summary["bench_a_v2"] = new | dict(adopted=good)
        b.say(f"eval bench_a_v2 sw{sw_probe:g} {new['all12']} adopted {good}")
    variant = ks.replace(variant, strength=OLD_STRENGTH * adopted)
    summary["variant_strength"] = dict(multiple_of_v1=adopted, strength=variant.strength)
    save()

    # ---- 9. bench b with the default space ----
    rows = code_rows("b_chameleon_default", default, b.CODES)
    result = code_metrics(rows, b.CODES)
    result["csd_to_own_nostyle"] = b.to_nostyle(
        judges, rows, {k: EXTRA / f"lora_only_{k}.png" for k in b.PROMPTS})
    others = [c for c in b.CODES if c not in PROBE_CODES]
    result["non_probe6"] = code_metrics([r for r in rows if r["code"] in others], tuple(others))
    result["code_norms"] = {str(c): float(np.linalg.norm(ks.sref_from_code(default, c).tokens)) for c in b.CODES}
    summary["bench_b_default"] = result
    save()
    b.say(f"eval bench_b default {({k: v for k, v in result.items() if k not in ('per_code', 'non_probe6')})}")
    b.bundle("bench", packed)

    # ---- 10. sw dials ----
    dials: dict[str, list[Row]] = {}
    for name, case, style in (("u10_desk", desk, u10), ("s02_bench", bench, s02)):
        rows = [draw("c_dial_v2", f"{name}__sw{round(sw * 100):03d}", case["name"], case["seed"],
                     from_ref(variant, style, sw), dict(style=style, caption=case["caption"], sw=sw)) for sw in DIAL]
        dials[name] = judged(rows)
    prompt, seed = b.PROMPTS["lighthouse"]
    rows = judged([draw("c_dial_v2", f"code271828__sw{round(sw * 100):03d}", "lighthouse", seed,
                        ks.sref_from_code(default, 271828, sw), dict(caption=prompt, sw=sw)) for sw in DIAL])
    with b.exact():
        e = judges.embed("csd", [b.rgb(OUT / r["path"]) for r in rows], bs=8)
    zero, one = DIAL.index(0.0), DIAL.index(1.0)
    dials["code271828_lighthouse"] = [r | dict(csd_to_sw0=float(e[i] @ e[zero]), csd_to_sw1=float(e[i] @ e[one]))
                                      for i, r in enumerate(rows)]
    records.update({f"{r['arm']}/{r['name']}": r for r in dials["code271828_lighthouse"]})
    summary["dials"] = dials
    summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save()
    b.say("eval dials done")
    b.bundle("dial", packed)

    # ---- 11. a fresh cli process must route --sref to the default space ----
    del pipe, dit, judges
    gc.collect()
    torch.cuda.empty_cache()
    prompt, seed = b.PROMPTS["fox"]
    target = OUT / "cli_smoke_v2_sref42.png"
    done = subprocess.run(
        [sys.executable, "-m", "chameleon.krea2_sref", "--space", str(OUT / "space"), "--sref", "42", "--prompt",
         prompt, "--seed", str(seed), "--out", str(target), "--turbo", turbo, "--lora", lora, "--processor",
         processor], capture_output=True, text=True, timeout=600)
    if done.returncode == 0:
        diff = np.abs(np.asarray(b.rgb(target)).astype(int)
                      - np.asarray(b.rgb(OUT / "renders/b_chameleon_default/42__fox.png")).astype(int))
        summary["cli_smoke"] = dict(ok=True, max_abs_diff=int(diff.max()), mean_abs_diff=float(diff.mean()))
    else:
        summary["cli_smoke"] = dict(ok=False, error=done.stderr[-1500:])
    b.say(f"eval cli smoke {summary['cli_smoke']}")
    summary |= dict(status="complete", wall_s=b.time() - b.START, gpu=gpu.name)
    save()
    b.bundle("final", packed)
    b.say("done all")


def apply(folder: Path) -> None:
    """Write the picked strengths into the local npz files; the first run's variant file is kept as *_v1.npz."""
    import numpy as np

    summary = b.read(folder / "summary_v2.json")

    def restrength(path: Path, strength: float) -> None:
        with np.load(path, allow_pickle=False) as f:
            values = {k: f[k] for k in f.files}
        values["strength"] = np.float64(strength)
        np.savez(path, **values)
        print(f"{path.name} strength {strength:.4f}")

    restrength(folder / "space/chameleon_sref_default.npz", summary["probe_default"]["strength"])
    variant, kept = folder / "space/chameleon_sref_space.npz", folder / "space/chameleon_sref_space_v1.npz"
    if summary["variant_strength"]["multiple_of_v1"] != 1.0:
        if not kept.exists():
            copyfile(variant, kept)
        restrength(variant, summary["variant_strength"]["strength"])


# ---- sheets --------------------------------------------------------------------------------------------------------

PAPER, INK, MUTED, LINE = (246, 242, 233), (38, 34, 30), (112, 104, 94), (214, 206, 192)
Cell = tuple[Path | None, str]


def grid(target: Path, title: str, note: str, columns: list[tuple[str, str]],
         rows: list[tuple[str, str, list[Cell]]], cell: int = 320, label: int = 250) -> None:
    """Contact sheet with ascii labels; refuses to clip any text."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int, bold: bool = False) -> Any:
        name = f"SF-Pro-Display-{'Bold' if bold else 'Regular'}.otf"
        return ImageFont.truetype(str(Path.home() / ".local/share/fonts/sf" / name), size)

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def wrap(value: str, face: Any, width: int) -> list[str]:
        lines, line = [], ""
        for word in value.split():
            trial = f"{line} {word}".strip()
            if probe.textlength(trial, font=face) > width and line:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + [line]

    gap, caption = 10, 30
    width = label + len(columns) * (cell + gap) + 2 * gap
    notes = wrap(note, font(19), width - 4 * gap)
    head = 62 + 25 * len(notes) + 66
    sheet = Image.new("RGB", (width, head + len(rows) * (cell + caption + gap) + 2 * gap), PAPER)
    draw = ImageDraw.Draw(sheet)

    def put(x: int, y: int, value: str, face: Any, fill: tuple[int, int, int], room: int) -> None:
        if not value.isascii() or draw.textlength(value, font=face) > room:
            raise ValueError(f"label is not ascii or wider than {room}px: {value!r}")
        draw.text((x, y), value, fill=fill, font=face)

    put(2 * gap, 14, title, font(34, True), INK, width - 4 * gap)
    for i, line in enumerate(notes):
        put(2 * gap, 60 + 25 * i, line, font(19), MUTED, width - 4 * gap)
    for i, (name, sub) in enumerate(columns):
        x = label + i * (cell + gap)
        put(x, head - 46, name, font(21, True), INK, cell)
        put(x, head - 20, sub, font(15), MUTED, cell)
    for j, (name, detail, cells) in enumerate(rows):
        y = head + j * (cell + caption + gap) + gap
        draw.line((gap, y - gap // 2, width - gap, y - gap // 2), fill=LINE)
        lines = wrap(name, font(20, True), label - 3 * gap)
        details = wrap(detail.replace("’", "'"), font(15), label - 3 * gap)
        if 12 + 24 * len(lines) + 19 * len(details) > cell + caption:
            raise ValueError(f"row label too tall: {name!r}")
        for k, line in enumerate(lines):
            put(2 * gap, y + 4 + 24 * k, line, font(20, True), INK, label - 2 * gap)
        for k, line in enumerate(details):
            put(2 * gap, y + 12 + 24 * len(lines) + 19 * k, line, font(15), MUTED, label - 2 * gap)
        for i, (path, value) in enumerate(cells):
            x = label + i * (cell + gap)
            if path is not None:
                with Image.open(path) as image:
                    im = image.convert("RGB")
                im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
                sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
            put(x, y + cell + 5, value, font(15), MUTED, cell)
    sheet.save(target, quality=92, optimize=True)
    print(f"wrote {target} {sheet.size}")


def sheets(folder: Path) -> None:
    """Bench b, the sw dials, the calibration probe and (if adopted) bench a."""
    v1, v2 = b.read(folder / "summary.json"), b.read(folder / "summary_v2.json")
    old, new = b.read(folder / "records.json"), b.read(folder / "records_v2.json")
    inputs = folder / "inputs"
    cases = b.read(inputs / "cases.json")
    prompts = list(b.PROMPTS)

    def b_text(m: Row) -> str:
        return (f"within-code csd {m['within_csd']:.3f}, within-code dino {m['within_dino']:.3f}, diversity "
                f"{m['diversity']:.3f}, clip-t {m['clip_t']:.3f}")

    lyra, mine, fisher = v1["bench_b"]["lyra"], v2["bench_b_default"], v1["bench_b"]["chameleon"]
    scale, norm = v2["probe_default"]["scale"], v2["probe_default"]["norm"]

    def shot(records: dict[str, Row], key: str) -> Cell:
        r = records[key]
        return folder / r["path"], f"clip-t {r['clip_t']:.2f}"

    rows = [("no style", "Left four: stock Turbo. Right four: Turbo + Ostris LoRA.",
             [shot(old, f"b_{arm}/{p}") for arm in ("base", "lora_only") for p in prompts])]
    rows += [(f"--sref {code}",
              f"within csd: Lyra {lyra['per_code'][str(code)]['within_csd']:.2f}, Chameleon "
              f"{mine['per_code'][str(code)]['within_csd']:.2f}"
              + (" [scale probe code]" if code in PROBE_CODES else ""),
              [shot(old, f"b_lyra/{code}__{p}") for p in prompts]
              + [shot(new, f"b_chameleon_default/{code}__{p}") for p in prompts]) for code in b.CODES]
    grid(folder / "benchB_random_codes_v2_lyra_vs_chameleon_default.jpg",
         "Random --sref codes: Lyra default vs Chameleon-K2 default (orthonormal centroid PCA)",
         f"Left four columns Lyra (strength 6, stock Turbo, reused renders), right four Chameleon-K2 default (Turbo + "
         f"Ostris LoRA, median code norm {norm:.0f} = {scale:g} x 3240). The same integer means a different style in "
         f"each space: compare consistency along a row, not matching looks. Lyra: {b_text(lyra)}. Chameleon-K2 "
         f"default: {b_text(mine)}. Old Chameleon Fisher codes (not shown): {b_text(fisher)}. Codes 1024 and 271828 "
         f"picked the scale; on the other six within-code csd is {mine['non_probe6']['within_csd']:.3f}.",
         [(f"{n}: {p}", "") for n in ("Lyra", "Chameleon") for p in prompts], rows, cell=300, label=210)

    # calibration probe
    rows = []
    for s in SCALES:
        m = v2["probe_default"]["table"][str(s)]
        rows.append((f"x{s:g}", f"norm {3240 * s:.0f}; within csd {m['within_csd']:.2f}, clip-t {m['clip_t']:.2f}, "
                                f"diversity {m['diversity']:.2f}",
                     [shot(new, f"probe_default/x{s:g}/{code}__{p}") for code in PROBE_CODES for p in prompts]))
    grid(folder / "probe_v2_code_scale.jpg", "Code scale probe, default space",
         f"Two codes x four prompts at three median block norms. Picked x{scale:g}.",
         [(f"{code}: {p}", "") for code in PROBE_CODES for p in prompts], rows, cell=300, label=210)

    # dials
    strength = v2["variant_strength"]["strength"]
    rows = []
    for key, name, detail in (("u10_desk", "u10 botanist desk", "variant space, read from the u10 reference"),
                              ("s02_bench", "s02 astronaut bench", "variant space, read from the s02 reference"),
                              ("code271828_lighthouse", "--sref 271828 lighthouse", "default space, integer code")):
        dial = v2["dials"][key]
        if "style" in dial[0]:
            first: Cell = (inputs / "refs" / f"{dial[0]['style']}.png", "reference")
            cells = [(folder / r["path"], f"csd {r['csd']:.2f}  dino {r['dino']:.2f}  clip-t {r['clip_t']:.2f}")
                     for r in dial]
        else:
            first = (None, "")
            cells = [(folder / r["path"], f"clip-t {r['clip_t']:.2f}  csd to sw 0 {r['csd_to_sw0']:.2f}")
                     for r in dial]
        rows.append((name, detail, [first, *cells]))
    grid(folder / "benchC_sw_dial_0_to_2x.jpg", "--sw dial: 0 to 2x of the calibrated strength",
         f"sw multiplies each space's calibrated strength: 0 = style off, 1 = calibrated, 2 = double. Image rows: "
         f"variant strength {strength:.2f}. Code row: default strength {v2['probe_default']['strength']:.2f}. u10 and "
         "s02 were seen in the fit, so this shows the dial, not held-out quality. csd = style match to the reference.",
         [("Reference", "")] + [(f"--sw {sw:g}", "") for sw in DIAL], rows, cell=340, label=250)

    if v2.get("bench_a_v2", {}).get("adopted"):
        bench, before = v2["bench_a_v2"], v1["bench_a"]

        def mean_text(m: Row) -> str:
            return f"mean {m['csd']:.3f} / {m['dino']:.3f} / {m['clip_t']:.3f}"

        def scores(r: Row) -> str:
            return f"csd {r['csd']:.2f}  dino {r['dino']:.2f}  clip-t {r['clip_t']:.2f}"

        columns = [("Reference", "csd / dino / clip-t"), ("Lyra sref_image", mean_text(before["lyra"]["all12"])),
                   ("Chameleon-K2 old", mean_text(before["chameleon"]["all12"])),
                   (f"Chameleon-K2 {bench['sw']:g}x", mean_text(bench["all12"]))]
        rows = []
        for c in cases["locked12"]:
            head, _, rest = c["style"].partition("_")
            cells: list[Cell] = [(inputs / "refs" / f"{c['style']}.png", f"seed {c['seed']}")]
            for records, arm in ((old, "a_lyra"), (old, "a_chameleon"), (new, "a_chameleon_v2")):
                r = records[f"{arm}/{c['name']}"]
                cells.append((folder / r["path"], scores(r)))
            tag = " [probe]" if c["style"] in b.PROBE else ""
            rows.append((f"{head} {rest.replace('h3_', '').replace('_', ' ')}{tag}", c["caption"], cells))
        grid(folder / "benchA_v2_12_locked_higher_sw.jpg", "Image to sref: 12 locked styles at a higher strength",
             f"Same prompts and seeds. Old strength {OLD_STRENGTH}, new {strength:.2f}. Lyra and old Chameleon renders "
             f"are reused. csd higher is better, dino (leakage) lower. Mean csd on the 8 non-probe styles: Lyra "
             f"{before['lyra']['non_probe8']['csd']:.3f}, old {before['chameleon']['non_probe8']['csd']:.3f}, new "
             f"{bench['non_probe8']['csd']:.3f}.", columns, rows, cell=360, label=270)


if __name__ == "__main__":
    command = sys.argv[1]
    if command in ("pack", "apply", "sheets"):
        {"pack": pack, "apply": apply, "sheets": sheets}[command](Path(sys.argv[2]))
    else:
        {"stage": stage, "run": run}[command]()
