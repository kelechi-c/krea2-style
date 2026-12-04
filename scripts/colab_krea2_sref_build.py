"""Fit the chameleon-k2 sref space on krea-2-turbo + ostris and benchmark it against lyra, on one Colab A100.

zero gradient training: closed-form fisher subspace, then 8-step guidance-0 renders at 768 with shared seeds.

  pack <dir>     local: cases, refs, metadata, lyra nodes.py and the upstream pipeline into one folder
  stage          vm: weights, lyra files, judges, dataset images
  run            vm: features, fit, parity checks, probe, benches a / b / c, nearest codes, cli smoke
  sheets <run>   local: warm-paper contact sheets from the pulled run folder
"""
from __future__ import annotations

import gc
import importlib.util
import json
import subprocess
import sys
import tarfile
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from statistics import mean
from time import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
IN = Path("/content/inputs")
OUT = Path("/content/out/sref")
HUB = Path("/hf/hub")
PULL = Path("/content/out/pull")  # per-phase tar parts the caller downloads while the run continues
TURBO_REV = "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
RAW_REV = "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603"
OSTRIS_REV = "269e1e4266b89bbabdc64a4f8cebfa0b7254078a"
PROCESSOR_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
LYRA_REV = "519c74bb27afae246f2fe8182f419210866c2cde"
DATA = "tensorkelechi/krea2-style-refs"
DATA_REV = "989934cee637f39dfd7be5107a691be408327a71"
LYRA_FILES = ("sref_space.npz", "sref_space_variant.npz", "sref_image.npz")
SIZE, STEPS = 768, 8
PROBE = ("s10_illuminated_vellum_miniature", "s04_h3_sunlit_storybook_gouache",
         "s17_swiss_international_poster", "s25_sumi_e_zen_ink_wash")
SHOW = ("u10_user_sref_grid", "s12_h3_monochrome_collage_magenta", "s02_h3_dreamy_cerulean_gouache",
        "s143_flour_sack_cinema_poster")
SCENES = ("botanist_desk", "astronaut_bench")
CODES = (42, 1024, 7777, 31415, 99999, 271828, 768519172, 1337420)
PROMPTS = {
    "fox": ("a red fox sitting on a snowy stone bridge", 4101),
    "espresso": ("an espresso machine on a sunlit marble counter", 4102),
    "lighthouse": ("a lone lighthouse on rocky cliffs at dusk", 4103),
    "bicycle": ("a vintage bicycle leaned against a brick wall", 4104),
}
GRID_R, GRID_REG = (128, 256, 300), (0.03, 0.1, 0.3, 1.0)
HIGH = (4.0, 7.5, 10.0)  # added after the first pass peaked at the top of 1 / 1.5 / 2 / lyra-norm
DINO_MAX, CLIP_MIN = 0.14, 0.23
LYRA_NORM = 6.0 * 540.0
PUBLISHED = {  # earlier runs, same 12 cases and judges
    "base_raw_28step": dict(csd=0.1263, dino=0.0366, clip_t=0.3043, latency_s=None, gpu="H100"),
    "ostris_full_vlm_vae_h100": dict(csd=0.6026, dino=0.0971, clip_t=0.2272, latency_s=2.91, gpu="H100"),
    "ostris_full_vlm_vae_a100": dict(csd=0.6048, dino=0.0937, clip_t=0.2295, latency_s=6.67, gpu="A100"),
}
Row = dict[str, Any]
START = time()


def say(message: str) -> None:
    """Flush a timestamped progress line."""
    print(f"[{time() - START:7.1f}s] {message}", flush=True)


def write(path: Path, value: Any) -> None:
    """Atomically write a json receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def read(path: Path) -> Any:
    """Load a json file."""
    return json.loads(path.read_text())


def metadata(folder: Path) -> list[Row]:
    """The v3 manifest rows."""
    return [json.loads(line) for line in (folder / "metadata_v3.jsonl").read_text().splitlines() if line]


def splits(rows: list[Row]) -> tuple[list[Row], list[Row], set[str]]:
    """Train rows (fit), held-out rows of the six non-locked eval styles (fit choice), and the locked 12 styles."""
    ostris = read(IN / "cases.json")["locked12"]
    locked = {c["style"] for c in ostris}
    train = [r for r in rows if r["split"] == "train"]
    evaluation = {r["style_id"] for r in rows if r["split"] == "eval"}
    held = [r for r in rows if r["split"] == "eval" and r["style_id"] not in locked]
    styles = {r["style_id"] for r in train}
    if (len(train), len(styles), len(locked), len(evaluation)) != (883, 219, 12, 18) or styles & evaluation:
        raise ValueError(f"unexpected split: {len(train)} images, {len(styles)} styles, {styles & evaluation}")
    return train, held, locked


# ---- pack / stage --------------------------------------------------------------------------------------------------


def pack(folder: Path) -> None:
    """Exact cases, seeds and refs of the earlier runs."""
    runs = ROOT / "runs"
    (folder / "refs").mkdir(parents=True, exist_ok=True)
    ostris = [r for r in read(runs / "krea2_ostris_compare/records.json")["comparison"] if r["arm"] == "ostris_lora"]
    locked = []
    for r in ostris:
        copyfile(runs / "krea2_style_lora_v4/eval_inputs" / f"{r['style_id']}__ref.png",
                 folder / "refs" / f"{r['style_id']}.png")
        locked.append(dict(name=r["style_id"], style=r["style_id"], seed=r["seed"], caption=r["target_caption"],
                           ref_image_id=r["ref_image_id"]))
    turbo = read(runs / "krea2_v4_on_turbo/records.json")["records"]
    refs = read(runs / "krea2_v3_showcase/config.json")["refs"]
    show = []
    for style in SHOW:
        source = next(p for p in (runs / "krea2_v3_showcase/refs").glob(f"{style}__*.png"))
        copyfile(source, folder / "refs" / f"{style}.png")
        for scene in SCENES:
            r = turbo[f"ostris/{style}__{scene}"]
            show.append(dict(name=r["name"], style=style, scene=scene, seed=r["seed"], caption=r["caption"],
                             ref_note=refs[style]))
    if len(locked) != 12 or len(show) != 8:
        raise ValueError("unexpected case matrix")
    write(folder / "cases.json", dict(locked12=locked, showcase=show))
    copyfile(runs / "krea2_style_refs_v3/metadata_v3.jsonl", folder / "metadata_v3.jsonl")
    copyfile(ROOT.parent / "krea2-sref-adapter/nodes.py", folder / "lyra_nodes.py")
    print(f"packed {len(locked)} locked and {len(show)} showcase cases")


def snapshot(repo: str, rev: str, kind: str = "models") -> Path:
    """Local hub snapshot directory."""
    return HUB / f"{kind}--{repo.replace('/', '--')}" / "snapshots" / rev


def stage() -> None:
    """Download everything before the gpu work starts."""
    from huggingface_hub import hf_hub_download, snapshot_download

    token = Path("/hf/token").read_text().strip()

    def fetch(repo: str, rev: str | None, patterns: list[str], kind: str = "model") -> None:
        begin = time()
        snapshot_download(repo, revision=rev, allow_patterns=patterns, token=token, cache_dir=HUB, repo_type=kind)
        say(f"stage {repo} done in {time() - begin:.0f}s")

    fetch("krea/Krea-2-Turbo", TURBO_REV, ["model_index.json", "scheduler/*", "transformer/*"])
    fetch("krea/Krea-2-Raw", RAW_REV, ["text_encoder/*", "tokenizer/*", "vae/*"])
    fetch("Qwen/Qwen3-VL-4B-Instruct", PROCESSOR_REV, ["*.json", "merges.txt"])
    turbo, raw = snapshot("krea/Krea-2-Turbo", TURBO_REV), snapshot("krea/Krea-2-Raw", RAW_REV)
    for name in ("text_encoder", "tokenizer", "vae"):
        if not (turbo / name).exists():
            (turbo / name).symlink_to(raw / name, target_is_directory=True)
    hf_hub_download("ostris/krea2_turbo_style_reference", "krea2_style_reference.safetensors", revision=OSTRIS_REV,
                    local_dir=IN / "adapters", token=token)
    for name in LYRA_FILES:
        hf_hub_download("lyraaaa/krea2-sref-adapter", name, revision=LYRA_REV, local_dir=IN / "lyra", token=token)
    fetch("tomg-group-umd/CSD-ViT-L", None, ["pytorch_model.bin"])
    fetch("facebook/dinov2-base", None, ["*.json", "*.safetensors"])
    fetch("openai/clip-vit-large-patch14", None, ["*.json", "*.txt", "model.safetensors"])
    train, held, _ = splits(metadata(IN))
    fetch(DATA, DATA_REV, [r["file_name"] for r in train + held], "dataset")
    say("stage done")


# ---- render and score ----------------------------------------------------------------------------------------------


def rgb(path: Path) -> Any:
    """Read an rgb image."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


@contextmanager
def exact() -> Iterator[None]:
    """Judges run with tf32 off."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    """A synchronized wall time."""
    import torch

    torch.cuda.synchronize()
    begin = time()
    value = fn()
    torch.cuda.synchronize()
    return value, time() - begin


def render(pipe: Any, ks: Any, prompt: tuple[Any, Any], arm: str, key: str, seed: int, style: Any, on: bool,
           extra: Row) -> Row:
    """One saved, timed render with the lora enabled or disabled."""
    path = OUT / "renders" / arm / f"{key}.png"
    pipe.transformer.enable_adapters() if on else pipe.transformer.disable_adapters()
    embeds, mask = (t.to("cuda") for t in prompt)
    image, seconds = timed(lambda: ks.sample(pipe, embeds, mask, seed, style, SIZE, STEPS))
    if image.size != (SIZE, SIZE):
        raise RuntimeError(f"unexpected size {image.size}")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return extra | dict(arm=arm, name=key, seed=seed, path=str(path.relative_to(OUT)), latency_s=seconds)


def score(judges: Any, rows: list[Row], refs: dict[str, Any]) -> list[Row]:
    """Clip-t against the caption; csd and dinov2 against the reference where a row has one."""
    images = [rgb(OUT / r["path"]) for r in rows]
    with exact():
        clip = judges.embed("clip", images, bs=8)
        captions = judges.text([r["caption"] for r in rows])
        scored = [r | dict(clip_t=float(clip[i] @ captions[i])) for i, r in enumerate(rows)]
        if rows[0].get("style") in refs:
            sources = [refs[r["style"]] for r in rows]
            a, b = judges.embed("csd", sources, bs=8), judges.embed("csd", images, bs=8)
            c, d = judges.embed("dino", sources, bs=8), judges.embed("dino", images, bs=8)
            scored = [r | dict(csd=float(a[i] @ b[i]), dino=float(c[i] @ d[i])) for i, r in enumerate(scored)]
    return scored


def pairwise(judges: Any, rows: list[Row]) -> Row:
    """Bench b: similarity inside a code (across prompts) against similarity across codes."""
    images = [rgb(OUT / r["path"]) for r in rows]
    with exact():
        csd, dino = judges.embed("csd", images, bs=8), judges.embed("dino", images, bs=8)
    sims = {name: (e @ e.T).numpy() for name, e in (("csd", csd), ("dino", dino))}
    pairs = list(combinations(range(len(rows)), 2))
    within = [(i, j) for i, j in pairs if rows[i]["code"] == rows[j]["code"]]
    cross = [(i, j) for i, j in pairs if rows[i]["code"] != rows[j]["code"]
             and rows[i]["prompt"] != rows[j]["prompt"]]
    same = [(i, j) for i, j in pairs if rows[i]["code"] != rows[j]["code"] and rows[i]["prompt"] == rows[j]["prompt"]]

    def over(name: str, chosen: list[tuple[int, int]]) -> float:
        return float(mean(float(sims[name][i, j]) for i, j in chosen))

    out = dict(within_csd=over("csd", within), within_dino=over("dino", within),
               clip_t=mean(r["clip_t"] for r in rows), latency_s=mean(r["latency_s"] for r in rows))
    if cross:
        out |= dict(between_csd=over("csd", cross), between_dino=over("dino", cross),
                    diversity=1 - over("csd", cross), diversity_same_prompt=1 - over("csd", same),
                    consistency_margin=over("csd", within) - over("csd", cross),
                    dino_margin=over("dino", within) - over("dino", cross),
                    per_code={str(c): dict(
                        within_csd=over("csd", [(i, j) for i, j in within if rows[i]["code"] == c]),
                        within_dino=over("dino", [(i, j) for i, j in within if rows[i]["code"] == c]))
                        for c in CODES})
    return out


def to_nostyle(judges: Any, rows: list[Row], own: dict[str, Path]) -> float:
    """Mean csd between each styled render and the unstyled render of the same prompt and seed (lower = restyled)."""
    with exact():
        a = judges.embed("csd", [rgb(OUT / r["path"]) for r in rows], bs=8)
        b = judges.embed("csd", [rgb(own[r["prompt"]]) for r in rows], bs=8)
    return float((a * b).sum(1).mean())


def strip(judges: Any, rows: list[Row], ends: list[Any]) -> list[Row]:
    """Csd to both blend endpoints and clip-t for the demo strips."""
    images = [rgb(OUT / r["path"]) for r in rows]
    with exact():
        e = judges.embed("csd", images, bs=8)
        refs = judges.embed("csd", ends, bs=2)
        clip = judges.embed("clip", images, bs=8)
        captions = judges.text([r["caption"] for r in rows])
    return [r | dict(csd_u10=float(e[i] @ refs[0]), csd_s02=float(e[i] @ refs[1]),
                     clip_t=float(clip[i] @ captions[i])) for i, r in enumerate(rows)]


# ---- run -----------------------------------------------------------------------------------------------------------


def lyra_module() -> Any:
    """Import lyra's nodes.py as is, with comfyui stubbed, reading the downloaded adapter files."""
    comfy, patcher = types.ModuleType("comfy"), types.ModuleType("comfy.patcher_extension")
    comfy.patcher_extension = patcher
    sys.modules.update({"comfy": comfy, "comfy.patcher_extension": patcher,
                        "folder_paths": types.ModuleType("folder_paths")})
    spec = importlib.util.spec_from_file_location("lyra_nodes", IN / "lyra_nodes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.fetch = lambda name: str(IN / "lyra" / name)
    return module


def pick(table: dict[str, Row]) -> tuple[str, str]:
    """Rule fixed before any render: best csd among dino <= .14 and clip-t >= .23, else best composite."""
    passing = [k for k, m in table.items() if m["dino"] <= DINO_MAX and m["clip_t"] >= CLIP_MIN]
    if passing:
        return max(passing, key=lambda k: table[k]["csd"]), f"highest csd with dino <= {DINO_MAX}, clip-t >= {CLIP_MIN}"
    return (max(table, key=lambda k: table[k]["csd"] - 0.5 * table[k]["dino"] + 0.3 * table[k]["clip_t"]),
            "no setting passed both gates; best csd - .5 dino + .3 clip-t")


def means(rows: list[Row]) -> Row:
    """Average judge metrics and latency."""
    keys = ("csd", "dino", "clip_t", "latency_s")
    return {k: mean(r[k] for r in rows) for k in keys if k in rows[0]} | {"n": len(rows)}


def bundle(phase: str, packed: set[str], space: bool = False) -> None:
    """Tar the outputs of a finished phase into parts under 24 mb, then mark them ready."""
    files = [p for p in sorted(OUT.rglob("*")) if p.is_file() and p.suffix != ".tmp"
             and (space or p.parent.name != "space") and (str(p) not in packed or p.suffix == ".json")]
    PULL.mkdir(parents=True, exist_ok=True)
    archive = PULL / f"{phase}.tar"
    with tarfile.open(archive, "w") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(OUT)))
            packed.add(str(path))
    parts = []
    with archive.open("rb") as stream:
        while chunk := stream.read(24 * 1024 * 1024):
            part = PULL / f"{phase}.tar.{len(parts):03d}"
            part.write_bytes(chunk)
            parts.append(f"{part.name} {sha256(chunk).hexdigest()}")
    archive.unlink()
    write(PULL / f"{phase}.done.json", parts)
    say(f"stage bundled {phase}: {len(files)} files, {len(parts)} parts")


def run() -> None:
    """The whole experiment."""
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cuda = torch.device("cuda")
    cases = read(IN / "cases.json")
    train, held, locked = splits(metadata(IN))
    data = snapshot(DATA, DATA_REV, "datasets")
    turbo = str(snapshot("krea/Krea-2-Turbo", TURBO_REV))
    processor = str(snapshot("Qwen/Qwen3-VL-4B-Instruct", PROCESSOR_REV))
    lora = str(IN / "adapters/krea2_style_reference.safetensors")
    gpu = torch.cuda.get_device_properties(0)
    config: Row = dict(
        platform="colab", gpu=gpu.name, total_gib=gpu.total_memory / 2**30, model="krea/Krea-2-Turbo",
        model_revision=TURBO_REV, raw_revision_encoder_vae=RAW_REV, ostris_revision=OSTRIS_REV,
        processor_revision=PROCESSOR_REV, lyra_revision=LYRA_REV, dataset=DATA, dataset_revision=DATA_REV,
        dtype="bf16", stats_dtype="fp32 (gram accumulated fp64)", resolution=SIZE, steps=STEPS, guidance_scale=0.0,
        fit="219 train styles / 883 images; all 18 eval styles excluded",
        fit_choice="r and reg by between/within on the 28 images of the 6 non-locked eval styles",
        picture="256x384 lanczos, lyra PICTURE template, 108 tokens", probe=list(PROBE), codes=list(CODES),
        prompts=PROMPTS, grid_r=GRID_R, grid_reg=GRID_REG, gates=dict(dino_max=DINO_MAX, clip_t_min=CLIP_MIN),
        arms=dict(lyra="stock turbo (adapter disabled), sref_image + sref_space_variant, strength 6, loosen 0",
                  lyra_codes="stock turbo, sref_space, strength 6", chameleon="turbo + ostris lora, 108 tokens, no vae",
                  raw108="turbo + ostris lora, uncompressed 108 picture tokens appended (ceiling of the compression)",
                  vlm_only="turbo + ostris lora, picture in the vlm prompt (384^2), no vae latents",
                  base="stock turbo, no style", lora_only="turbo + ostris lora, no style"),
        judges="chameleon.judges csd / dinov2-base / clip vit-l-14, fp32, tf32 off",
        latency_scope="synchronized batch-one pipeline call with precomputed text: 8 steps + decode; "
                      "picture read time reported separately",
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        module_sha256=sha256(Path(ks.__file__).read_bytes()).hexdigest(),
        packages={n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "accelerate", "numpy")},
    )
    write(OUT / "config.json", config)
    summary: Row = dict(status="running", published=PUBLISHED)

    refs = {c["style"]: rgb(IN / "refs" / f"{c['style']}.png") for c in cases["locked12"] + cases["showcase"]}

    # ---- 1. everything the text encoder has to do, then drop it ----
    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    layers = tuple(pipe.text_encoder_select_layers)
    if layers != ks.LAYERS:
        raise ValueError(f"layer taps differ: {layers}")
    prefix = pipe.tokenizer(pipe.prompt_template_encode_prefix)["input_ids"]
    picture_ids = pipe.vl_processor.tokenizer(ks.PICTURE)["input_ids"]
    if len(prefix) != ks.PREFIX or picture_ids[:ks.PREFIX] != prefix:
        raise ValueError("lyra picture template does not start with the pipeline prefix")

    states: dict[str, Any] = {}
    read_times = []
    text: dict[str, tuple[Any, Any]] = {}
    with torch.inference_mode():
        files = {r["image_id"]: data / r["file_name"] for r in train + held}
        for i, (key, path) in enumerate(files.items()):
            states[key] = ks.picture_states(pipe, rgb(path)).cpu()
            if (i + 1) % 200 == 0:
                say(f"stage encoded {i + 1}/{len(files)} pictures")
        for style, image in refs.items():
            value, seconds = timed(lambda: ks.picture_states(pipe, image))
            states[f"ref/{style}"] = value.cpu()
            read_times.append(seconds)

        def encode(prompt: str, view: Any = None) -> tuple[Any, Any]:
            embeds, mask = pipe.encode_prompt(prompt, view, 1, 512, cuda)
            return embeds.cpu(), mask.cpu()

        vlm_times = []
        for case in cases["locked12"] + cases["showcase"]:
            text[case["name"]] = encode(case["caption"])
        for case in cases["locked12"]:
            view = pipe._prep_vl_images([pipe._to_chw_tensor(refs[case["style"]]).to(cuda)], 384**2)
            value, seconds = timed(lambda: encode(case["caption"], view))
            text[f"vlm/{case['name']}"] = value
            vlm_times.append(seconds)
        for key, (prompt, _) in PROMPTS.items():
            text[key] = encode(prompt)
    say(f"smoke encoded {len(states)} pictures and {len(text)} prompts")
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 2. dit + lora, features on the adapted and the stock manifold ----
    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights(lora, adapter_name="ostris")
    wrapped = [n for n, m in dit.named_modules() if "ostris" in getattr(m, "lora_A", {})]
    counts = {part: sum(n.startswith(part) for n in wrapped)
              for part in ("text_fusion", "txt_in", "transformer_blocks")}
    config["ostris_wrapped_linears"] = counts | {"total": len(wrapped)}
    write(OUT / "config.json", config)
    say(f"smoke ostris wrapped linears {config['ostris_wrapped_linears']}")
    if not counts["text_fusion"] and not counts["txt_in"]:
        raise RuntimeError("the lora does not touch the text path")

    def adapters(on: bool) -> None:
        dit.enable_adapters() if on else dit.disable_adapters()

    def features(keys: list[str], on: bool, batch: int) -> np.ndarray:
        adapters(on)
        out = np.empty((len(keys), ks.TOKENS * ks.DIM), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(keys), batch):
                stack = torch.stack([states[k] for k in keys[i:i + batch]]).to(cuda)
                out[i:i + batch] = ks.style_tokens(dit, stack).flatten(1).cpu().numpy()
        return out

    train_keys = [r["image_id"] for r in train]
    held_keys = [r["image_id"] for r in held]
    ref_keys = [f"ref/{s}" for s in refs]
    labels = [r["style_id"] for r in train]
    held_labels = [r["style_id"] for r in held]
    x, x_held = features(train_keys, True, 8), features(held_keys, True, 8)
    x_stock, x_held_stock = features(train_keys, False, 8), features(held_keys, False, 8)
    ref_x = dict(zip(refs, features(ref_keys, True, 1), strict=True))
    ref_stock = dict(zip(refs, features(ref_keys, False, 1), strict=True))
    adapters(True)
    with torch.inference_mode():
        probe_state = states[ref_keys[0]][None].to(cuda)
        ks.style_tokens(dit, probe_state)
        _, fusion_s = timed(lambda: ks.style_tokens(dit, probe_state).cpu())
    del states
    gc.collect()
    say("smoke features done")

    # ---- 3. lyra parity: its encoder on our stock features ----
    lyra = lyra_module()
    image_map = lyra.image_map()
    encode_l = image_map["encode"].float().numpy()
    bias_l = image_map["bias"].float().numpy()
    gram_l = image_map["gram"]
    sd_l = lyra.space("variant")[1]

    def lyra_read(tokens: np.ndarray) -> np.ndarray:
        return tokens @ encode_l.T - bias_l

    z_l = lyra_read(x_stock)
    z_l_means, _, _ = ks.centroids(z_l, labels)
    lyra_parity = dict(
        image_std_over_sd_median=float(np.median(z_l.std(0) / sd_l)),
        centroid_std_over_sd_median=float(np.median(z_l_means.std(0) / sd_l)),
        mean_abs_over_sd_median=float(np.median(np.abs(z_l.mean(0)) / sd_l)),
        train=ks.within_between(z_l, labels), held=ks.within_between(lyra_read(x_held_stock), held_labels),
        held_block_space=ks.within_between(lyra_read(x_held_stock) @ np.linalg.cholesky(gram_l), held_labels),
        reported_by_lyra=dict(within=178e3, between=154e3, within_over_between=178 / 154, images=868, styles=126),
    )
    summary["lyra_parity"] = lyra_parity
    say(f"smoke lyra parity {json.dumps({k: lyra_parity[k] for k in ('image_std_over_sd_median', 'mean_abs_over_sd_median', 'train')})}")
    if not 1 / 3 < lyra_parity["centroid_std_over_sd_median"] < 3:
        write(OUT / "summary.json", summary)
        raise RuntimeError(f"lyra feature path mismatch: {lyra_parity}")

    # ---- 4. the closed-form fit ----
    begin = time()
    pca = ks.pca(x)
    grid = []
    for r in GRID_R:
        y_held = ks.project(pca, x_held, r)
        for reg in GRID_REG:
            f = ks.fisher(pca, labels, r=r, reg=reg)
            z = ks.principal(pca, f.r) @ f.weights
            grid.append(dict(r=f.r, reg=reg, held=ks.within_between(y_held @ f.weights, held_labels),
                             train=ks.within_between(z, labels)))
    best = max(grid, key=lambda g: g["held"]["between_over_within"])
    solved = ks.fisher(pca, labels, r=best["r"], reg=best["reg"])
    space = ks.build(pca, solved, labels)
    fit_s = time() - begin
    z = x @ space.encode.T - space.bias
    z_held = x_held @ space.encode.T - space.bias
    exact = ks.principal(pca, solved.r) @ solved.weights
    whiten = np.linalg.cholesky(space.gram)

    def offsets(tokens: np.ndarray) -> np.ndarray:
        return tokens - pca.mean

    recon = z_held @ space.basis
    code_sizes = [ks.size_of(space, ks.code_coords(space, c)) for c in range(1000)]
    summary["fit"] = dict(
        chosen=dict(r=best["r"], reg=best["reg"]), grid=grid, seconds=fit_s,
        top_eigenvalues=[float(v) for v in solved.values[:8]], last_eigenvalue=float(solved.values[-1]),
        dual_error=float(np.abs(space.encode @ space.basis.T - np.eye(64)).max()),
        encode_roundtrip_error=float(np.abs(z - exact).max() / exact.std()),
        raw_token_space=dict(train=ks.within_between(ks.principal(pca, len(labels)), labels),
                             held=ks.within_between(offsets(x_held), held_labels)),
        pca_space=ks.within_between(ks.principal(pca, solved.r), labels),
        fisher_coords=dict(train=ks.within_between(z, labels), held=ks.within_between(z_held, held_labels)),
        fisher_block_space=dict(train=ks.within_between(z @ whiten, labels),
                                held=ks.within_between(z_held @ whiten, held_labels)),
        held_reconstruction_r2=float(1 - ((offsets(x_held) - recon) ** 2).sum() / (offsets(x_held) ** 2).sum()),
        norms=dict(mean=float(np.linalg.norm(pca.mean)), token_block=float(np.linalg.norm(x, axis=1).mean()),
                   centred_block=float(np.linalg.norm(pca.centred, axis=1).mean()), style_size=space.style_size,
                   image_offset_before_rescale=float(np.mean([ks.size_of(space, v) for v in z])),
                   code_offset_median=float(np.median(code_sizes)), lyra_at_strength_6=LYRA_NORM),
    )
    ks.save_space(space, OUT / "space")
    reloaded = ks.load_space(OUT / "space")
    if not np.allclose(reloaded.basis, space.basis) or not np.allclose(reloaded.encode, space.encode):
        raise RuntimeError("npz roundtrip differs")
    space = reloaded
    write(OUT / "summary.json", summary)
    say(f"probe fit r {best['r']} reg {best['reg']} held between/within "
        f"{summary['fit']['fisher_coords']['held']['between_over_within']:.3f} vs raw "
        f"{summary['fit']['raw_token_space']['held']['between_over_within']:.3f}; style_size {space.style_size:.0f}")
    del x_stock, x_held_stock, pca, exact, recon
    gc.collect()

    # ---- rendering and scoring ----
    judges = Judges()
    packed: set[str] = set()
    records: dict[str, Row] = {}

    def draw(arm: str, key: str, text_key: str, seed: int, style: Any, on: bool, extra: Row) -> Row:
        return render(pipe, ks, text[text_key], arm, key, seed, style, on, extra)

    def judged(rows: list[Row]) -> list[Row]:
        scored = score(judges, rows, refs)
        keep(scored)
        return scored

    def keep(rows: list[Row]) -> None:
        for r in rows:
            records[f"{r['arm']}/{r['name']}"] = r
        write(OUT / "records.json", records)

    # parity: the injected forward must be the stock forward when nothing is injected
    case = cases["locked12"][0]
    embeds, mask = (t.to(cuda) for t in text[case["name"]])
    adapters(True)
    stock = np.asarray(ks.sample(pipe, embeds, mask, case["seed"]))
    mine = np.asarray(ks.sample(pipe, embeds, mask, case["seed"], ks.StyleBlock(None, 0.0)))
    adapters(False)
    off = np.asarray(ks.sample(pipe, embeds, mask, case["seed"]))
    adapters(True)
    block = np.asarray(ks.sample(pipe, embeds, mask, case["seed"], ks.sref_from_code(space, 42, 1.0, 0.0)))
    loose = np.asarray(ks.sample(pipe, embeds, mask, case["seed"], ks.StyleBlock(None, 1.0)))
    summary["parity"] = dict(
        injected_equals_stock=bool((stock == mine).all()), max_abs_diff=int(np.abs(stock.astype(int) - mine).max()),
        adapter_toggle_changes_pixels=bool((stock != off).any()), block_changes_pixels=bool((stock != block).any()),
        loosen_changes_pixels=bool((stock != loose).any()))
    write(OUT / "summary.json", summary)
    say(f"smoke parity {summary['parity']}")
    if summary["parity"]["max_abs_diff"] > 2 or not all(
            summary["parity"][k] for k in ("adapter_toggle_changes_pixels", "block_changes_pixels",
                                           "loosen_changes_pixels")):
        raise RuntimeError("injection parity failed")

    # ---- style builders ----
    def chameleon_ref(style: str, strength: float, loosen: float) -> Any:
        z_ref = ks.picture_coords(space, ref_x[style])
        return ks.block_from_coords(space, z_ref, strength, loosen)

    def lyra_style(z_raw: np.ndarray, strength: float, loosen: float, name: str = "variant") -> Any:
        tokens = lyra.block_from_coords(z_raw, strength, name).numpy().astype(np.float32)
        return ks.StyleBlock(tokens, loosen)

    def lyra_scaled(style: str) -> np.ndarray:
        a = lyra_read(ref_stock[style][None])[0]
        return a * (lyra.STYLE_SIZE / float(np.sqrt(a @ gram_l @ a)))

    def lyra_ref(style: str, strength: float = 6.0, loosen: float = 0.0) -> Any:
        return lyra_style(lyra_scaled(style), strength, loosen)

    def locked_case(case: Row) -> Row:
        return dict(style=case["style"], caption=case["caption"])

    # ---- 5. calibration probe ----
    probe_cases = [c for c in cases["locked12"] if c["style"] in PROBE]
    matched = round(LYRA_NORM / space.style_size, 2)
    settings = {f"{anchor}_s{s:g}_l{int(l)}": (anchor, s, l)
                for anchor in ("mean", "zero") for s in (1.0, 1.5, 2.0) for l in (0.0, 1.0)}
    settings |= {f"zero_lyranorm{matched:g}_l{int(l)}": ("zero", matched, l) for l in (0.0, 1.0)}
    settings |= {f"{anchor}_s{s:g}_l{int(l)}": (anchor, s, l)
                 for anchor in ("mean", "zero") for s in (*HIGH, matched) for l in (0.0, 1.0)
                 if not (anchor == "zero" and s == matched)}
    table = {}
    draw("warmup", "warmup", case["name"], case["seed"], chameleon_ref(case["style"], 1.0, 0.0), True, {})
    for key, (anchor, strength, loosen) in settings.items():
        candidate = ks.replace(space, anchor=anchor)
        rows = [draw(f"probe_cham/{key}", c["name"], c["name"], c["seed"],
                       ks.block_from_coords(candidate, ks.picture_coords(candidate, ref_x[c["style"]]), strength,
                                            loosen), True, locked_case(c)) for c in probe_cases]
        table[key] = means(judged(rows))
        say(f"probe cham {key} csd {table[key]['csd']:.3f} dino {table[key]['dino']:.3f} "
            f"clip {table[key]['clip_t']:.3f}")
    winner, rule = pick(table)
    anchor, strength, loosen = settings[winner]
    space = ks.replace(space, anchor=anchor, strength=strength, loosen=loosen)
    ks.save_space(space, OUT / "space")
    lyra_table, lyra_settings = {}, {f"s{s:g}_l{int(l)}": (s, l) for s in (4.5, 6.0, 9.0) for l in (0.0, 1.0)}
    for key, (s, l) in lyra_settings.items():
        rows = [draw(f"probe_lyra/{key}", c["name"], c["name"], c["seed"], lyra_ref(c["style"], s, l), False,
                       locked_case(c)) for c in probe_cases]
        lyra_table[key] = means(judged(rows))
        say(f"probe lyra {key} csd {lyra_table[key]['csd']:.3f} dino {lyra_table[key]['dino']:.3f} "
            f"clip {lyra_table[key]['clip_t']:.3f}")
    lyra_winner, lyra_rule = pick(lyra_table)
    summary["probe"] = dict(chameleon=table, winner=winner, rule=rule, setting=dict(anchor=anchor, strength=strength,
                            loosen=loosen), lyra=lyra_table, lyra_winner=lyra_winner, lyra_rule=lyra_rule)
    write(OUT / "summary.json", summary)
    say(f"probe winner {winner} ({rule}); lyra tuned {lyra_winner}")
    bundle("probe", packed, space=True)

    # ---- 6. bench a: image to sref on the 12 locked styles ----
    arms: dict[str, tuple[bool, Callable[[Row], Any], str]] = {
        "lyra": (False, lambda c: lyra_ref(c["style"]), ""),
        "chameleon": (True, lambda c: chameleon_ref(c["style"], 1.0, loosen), ""),
        "raw108": (True, lambda c: ks.StyleBlock(ref_x[c["style"]].reshape(ks.TOKENS, ks.DIM), loosen), ""),
        "vlm_only": (True, lambda c: None, "vlm/"),
        "base": (False, lambda c: None, ""),
        "lora_only": (True, lambda c: None, ""),
    }
    if lyra_settings[lyra_winner] != (6.0, 0.0):
        arms["lyra_tuned"] = (False, lambda c: lyra_ref(c["style"], *lyra_settings[lyra_winner]), "")
    bench_a = {}
    for arm, (on, make, text_prefix) in arms.items():
        rows = [draw(f"a_{arm}", c["name"], text_prefix + c["name"], c["seed"], make(c), on, locked_case(c))
                for c in cases["locked12"]]
        scored = judged(rows)
        rest = [r for r in scored if r["style"] not in PROBE]
        bench_a[arm] = dict(all12=means(scored), non_probe8=means(rest),
                            per_style={r["style"]: {k: r[k] for k in ("csd", "dino", "clip_t", "latency_s")}
                                       for r in scored})
        say(f"eval bench_a {arm} {bench_a[arm]['all12']}")
        summary["bench_a"] = bench_a
        write(OUT / "summary.json", summary)
    summary["read_seconds"] = dict(vlm_picture=mean(read_times[1:]), fusion_and_projection=fusion_s,
                                   vlm_prompt_with_picture=mean(vlm_times[1:]))
    bundle("bench_a", packed)

    # ---- 7. bench b: random integer codes ----
    spaces: dict[str, tuple[bool, Callable[[int], Any]]] = {
        "lyra": (False, lambda code: ks.StyleBlock(lyra.style_block(code, 6.0).numpy().astype(np.float32), 0.0)),
        "chameleon": (True, lambda code: ks.sref_from_code(space, code)),
    }

    bench_b = {}
    nostyle: dict[str, dict[str, Path]] = {}
    for arm, on in (("base", False), ("lora_only", True)):
        rows = [draw(f"b_{arm}", key, key, seed, None, on, dict(caption=prompt, prompt=key, code=0))
                for key, (prompt, seed) in PROMPTS.items()]
        scored = judged(rows)
        bench_b[arm] = pairwise(judges, scored)
        nostyle[arm] = {r["prompt"]: OUT / r["path"] for r in scored}
    for arm, (on, make) in spaces.items():
        rows = []
        for code in CODES:
            style = make(code)
            rows += [draw(f"b_{arm}", f"{code}__{key}", key, seed, style, on,
                            dict(caption=prompt, prompt=key, code=code)) for key, (prompt, seed) in PROMPTS.items()]
        scored = judged(rows)
        bench_b[arm] = pairwise(judges, scored)
        bench_b[arm]["csd_to_own_nostyle"] = to_nostyle(judges, scored, nostyle["lora_only" if on else "base"])
        say(f"eval bench_b {arm} {({k: v for k, v in bench_b[arm].items() if k != 'per_code'})}")
        summary["bench_b"] = bench_b
        write(OUT / "summary.json", summary)
    bundle("bench_b", packed)

    # ---- 8. bench c: showcase, blend strip, strength dial (these four styles were seen in the fit) ----
    for arm, on, make in (("lyra", False, lambda s: lyra_ref(s)),
                          ("chameleon", True, lambda s: chameleon_ref(s, 1.0, loosen))):
        rows = [draw(f"c_{arm}", c["name"], c["name"], c["seed"], make(c["style"]), on, locked_case(c))
                for c in cases["showcase"]]
        summary.setdefault("bench_c", {})[arm] = means(judged(rows))
    shows = {c["name"]: c for c in cases["showcase"]}
    u10, s02 = SHOW[0], SHOW[2]
    bench = shows[f"{u10}__astronaut_bench"]
    z_a, z_b = ks.picture_coords(space, ref_x[u10]), ks.picture_coords(space, ref_x[s02])
    l_a, l_b = lyra_scaled(u10), lyra_scaled(s02)
    blend_rows = []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        mixed = ks.sref_blend(space, [(z_a, 1 - t), (z_b, t)], 1.0, loosen)
        blend_rows.append(draw("c_blend_chameleon", f"t{round(t * 100):03d}", bench["name"], bench["seed"], mixed,
                                 True, dict(caption=bench["caption"], t=t)))
        blend_rows.append(draw("c_blend_lyra", f"t{round(t * 100):03d}", bench["name"], bench["seed"],
                                 lyra_style((1 - t) * l_a + t * l_b, 6.0, 0.0), False,
                                 dict(caption=bench["caption"], t=t)))
    desk = shows[f"{u10}__botanist_desk"]
    dial_rows = [draw("c_dial", f"sw{round(sw * 100):03d}", desk["name"], desk["seed"],
                        ks.block_from_coords(space, z_a, sw, loosen if sw else 0.0), True,
                        dict(caption=desk["caption"], sw=sw)) for sw in (0.0, 0.5, 1.0, 1.5, 2.0)]

    ends = [refs[u10], refs[s02]]
    summary["bench_c"]["blend"] = strip(judges, blend_rows, ends)
    summary["bench_c"]["dial"] = strip(judges, dial_rows, ends)
    keep(summary["bench_c"]["blend"] + summary["bench_c"]["dial"])
    say("eval bench_c done")
    write(OUT / "summary.json", summary)
    bundle("bench_c", packed)

    # ---- 9. nearest codes ----
    z_codes = {style: ks.picture_coords(space, ref_x[style]) for style in refs}
    begin = time()
    ks.code_noise()
    index_s = time() - begin
    nearest = {}
    for style in refs:
        code, sim = ks.nearest_code(space, z_codes[style])
        l_code, l_sim = lyra.nearest_code(lyra_read(ref_stock[style][None])[0])
        nearest[style] = dict(chameleon=dict(code=code, similarity=sim), lyra=dict(code=l_code, similarity=l_sim))
    summary["nearest_code"] = dict(search=ks.SEARCH, index_seconds=index_s, styles=nearest)
    say(f"eval nearest codes done, mean similarity chameleon "
        f"{mean(v['chameleon']['similarity'] for v in nearest.values()):.3f} lyra "
        f"{mean(v['lyra']['similarity'] for v in nearest.values()):.3f}")
    summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    write(OUT / "summary.json", summary)

    # ---- 10. the cli in a fresh process must reproduce a bench b render ----
    del pipe, dit, judges
    gc.collect()
    torch.cuda.empty_cache()
    prompt, seed = PROMPTS["fox"]
    target = OUT / "cli_smoke_sref42.png"
    done = subprocess.run(
        [sys.executable, "-m", "chameleon.krea2_sref", "--space", str(OUT / "space"), "--sref", "42",
         "--prompt", prompt, "--seed", str(seed), "--out", str(target), "--turbo", turbo, "--lora", lora,
         "--processor", processor], capture_output=True, text=True, timeout=900)
    if done.returncode == 0:
        a = np.asarray(rgb(target)).astype(int)
        b = np.asarray(rgb(OUT / "renders/b_chameleon/42__fox.png")).astype(int)
        summary["cli_smoke"] = dict(ok=True, max_abs_diff=int(np.abs(a - b).max()),
                                    mean_abs_diff=float(np.abs(a - b).mean()))
    else:
        summary["cli_smoke"] = dict(ok=False, error=done.stderr[-1500:])
    say(f"eval cli smoke {summary['cli_smoke']}")
    summary |= dict(status="complete", wall_s=time() - START, gpu=gpu.name)
    write(OUT / "summary.json", summary)
    bundle("final", packed)
    say("done all")


# ---- sheets --------------------------------------------------------------------------------------------------------

PAPER, INK, MUTED, LINE = (246, 242, 233), (38, 34, 30), (112, 104, 94), (214, 206, 192)


def sheets(folder: Path) -> None:
    """Warm-paper contact sheets with ascii labels."""
    from PIL import Image, ImageDraw, ImageFont

    runs = ROOT / "runs"
    summary, records = read(folder / "summary.json"), read(folder / "records.json")
    inputs = folder / "inputs"
    cases = read(inputs / "cases.json")

    def font(size: int, bold: bool = False) -> Any:
        name = f"SF-Pro-Display-{'Bold' if bold else 'Regular'}.otf"
        return ImageFont.truetype(str(Path.home() / ".local/share/fonts/sf" / name), size)

    def wrap(draw: Any, text: str, face: Any, width: int) -> list[str]:
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if draw.textlength(trial, font=face) > width and line:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + [line]

    def plain(text: str) -> str:
        text = text.replace("’", "'")
        if not text.isascii():
            raise ValueError(f"non-ascii label: {text!r}")
        return text

    def grid(out: str, title: str, note: str, columns: list[tuple[str, str]],
             rows: list[tuple[str, str, list[tuple[Path | None, str]]]], cell: int = 320, label: int = 250) -> None:
        """columns: (head, subhead); rows: (name, detail, [(image, caption)]). refuses to clip any text."""
        gap, caption = 10, 30
        width = label + len(columns) * (cell + gap) + 2 * gap
        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        notes = wrap(probe, plain(note), font(19), width - 4 * gap)
        head = 62 + 25 * len(notes) + 66
        height = head + len(rows) * (cell + caption + gap) + 2 * gap
        sheet = Image.new("RGB", (width, height), PAPER)
        draw = ImageDraw.Draw(sheet)

        def put(x: int, y: int, text: str, face: Any, fill: tuple[int, int, int], room: int) -> None:
            text = plain(text)
            if draw.textlength(text, font=face) > room:
                raise ValueError(f"label wider than {room}px: {text!r}")
            draw.text((x, y), text, fill=fill, font=face)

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
            lines = wrap(draw, plain(name), font(20, True), label - 3 * gap)
            details = wrap(draw, plain(detail), font(15), label - 3 * gap)
            if 12 + 24 * len(lines) + 19 * len(details) > cell + caption:
                raise ValueError(f"row label too tall: {name!r}")
            for k, line in enumerate(lines):
                put(2 * gap, y + 4 + 24 * k, line, font(20, True), INK, label - 2 * gap)
            for k, line in enumerate(details):
                put(2 * gap, y + 12 + 24 * len(lines) + 19 * k, line, font(15), MUTED, label - 2 * gap)
            for i, (path, text) in enumerate(cells):
                x = label + i * (cell + gap)
                if path is not None:
                    with Image.open(path) as image:
                        im = image.convert("RGB")
                    im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
                    sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
                put(x, y + cell + 5, text, font(15), MUTED, cell)
        sheet.save(folder / out, quality=92, optimize=True)
        print(f"wrote {folder / out} {sheet.size}")

    def ascii_name(style: str) -> str:
        head, _, rest = style.partition("_")
        return f"{head} {rest.replace('h3_', '').replace('_', ' ')}"

    def score_text(r: Row) -> str:
        return f"csd {r['csd']:.2f}  dino {r['dino']:.2f}  clip-t {r['clip_t']:.2f}"

    def old_text(r: Row) -> str:
        return f"csd {r['csd']:.2f}  dino {r['dino_leakage']:.2f}  clip-t {r['clip_t']:.2f}"

    def mean_text(m: Row) -> str:
        return f"mean {m['csd']:.3f} / {m['dino']:.3f} / {m['clip_t']:.3f}"

    def shot(arm: str, key: str) -> Path:
        return folder / records[f"{arm}/{key}"]["path"]

    def refcell(style: str, text: str) -> tuple[Path, str]:
        return inputs / "refs" / f"{style}.png", text

    strength = summary["probe"]["setting"]["strength"]
    tag = f"zero anchor, strength {strength:g}"
    baseline = {r["style_id"]: r for r in read(runs / "krea2_ostris_compare/records.json")["comparison"]
                if r["arm"] == "ostris_lora"}
    full = PUBLISHED["ostris_full_vlm_vae_h100"]
    bench = summary["bench_a"]

    # a: image to sref
    arms = [("lyra", "Lyra sref_image"), ("chameleon", "Chameleon-K2 sref"), ("vlm_only", "Ostris VLM-only")]
    columns = [("Reference", "csd / dino / clip-t")] + [(n, mean_text(bench[a]["all12"])) for a, n in arms]
    columns.append(("Ostris Full (earlier)", f"mean {full['csd']:.3f} / {full['dino']:.3f} / {full['clip_t']:.3f}"))
    rows = []
    for c in cases["locked12"]:
        cells: list[tuple[Path | None, str]] = [refcell(c["style"], f"seed {c['seed']}")]
        cells += [(shot(f"a_{a}", c["name"]), score_text(records[f"a_{a}/{c['name']}"])) for a, _ in arms]
        old = baseline[c["style"]]
        cells.append((runs / "krea2_ostris_compare" / old["path"], old_text(old)))
        probe = " [strength probe]" if c["style"] in PROBE else ""
        rows.append((ascii_name(c["style"]) + probe, c["caption"], cells))
    rest = {a: bench[a]["non_probe8"]["csd"] for a, _ in arms}
    grid("benchA_12_locked_lyra_vs_chameleon.jpg", "Image to sref: 12 locked styles, same prompts and seeds",
         "Krea-2-Turbo, 768px, 8 steps, guidance 0. csd = style match to reference (higher is better), dino = content "
         "leakage (lower), clip-t = prompt match (higher). Lyra: stock Turbo, strength 6. Chameleon-K2: Turbo + Ostris "
         f"LoRA, {tag}, no VAE reference. Ostris Full (VLM + VAE) is an earlier H100 run. All 12 styles are outside the "
         "fit; rows marked [strength probe] picked the strength. Mean csd on the other 8: "
         f"Lyra {rest['lyra']:.3f}, Chameleon-K2 {rest['chameleon']:.3f}, VLM-only {rest['vlm_only']:.3f}.",
         columns, rows, cell=360, label=270)

    # b: random codes
    b = summary["bench_b"]
    prompts = list(PROMPTS)

    def b_text(arm: str) -> str:
        m = b[arm]
        return (f"within-code csd {m['within_csd']:.3f}, within-code dino {m['within_dino']:.3f}, diversity "
                f"{m['diversity']:.3f}, clip-t {m['clip_t']:.3f}")

    columns = [(f"{n}: {p}", "") for n in ("Lyra", "Chameleon") for p in prompts]

    def pair(code: int) -> str:
        return (f"within csd: Lyra {b['lyra']['per_code'][str(code)]['within_csd']:.2f}, Chameleon "
                f"{b['chameleon']['per_code'][str(code)]['within_csd']:.2f}")

    rows = [("no style", "Left four: stock Turbo. Right four: Turbo + Ostris LoRA.",
             [(shot(f"b_{arm}", p), f"clip-t {records[f'b_{arm}/{p}']['clip_t']:.2f}")
              for arm in ("base", "lora_only") for p in prompts])]
    rows += [(f"--sref {code}", pair(code),
              [(shot(f"b_{arm}", f"{code}__{p}"), f"clip-t {records[f'b_{arm}/{code}__{p}']['clip_t']:.2f}")
               for arm in ("lyra", "chameleon") for p in prompts]) for code in CODES]
    grid("benchB_random_codes_lyra_vs_chameleon.jpg", "Random integer --sref codes: 8 codes x 4 prompts",
         f"Left four columns Lyra (strength 6), right four Chameleon-K2 ({tag}). The same integer means a different "
         f"style in each space, so compare consistency along a row, not matching looks. Lyra: {b_text('lyra')}. "
         f"Chameleon-K2: {b_text('chameleon')}. No-style floor for within csd: stock "
         f"{b['base']['within_csd']:.3f}, Ostris LoRA {b['lora_only']['within_csd']:.3f}.",
         columns, rows, cell=300, label=210)

    # c: showcase
    turbo = read(runs / "krea2_v4_on_turbo/records.json")["records"]
    columns = [("Reference", "style seen in the fit"), ("Lyra sref_image", "strength 6, stock Turbo"),
               ("Chameleon-K2 sref", tag), ("Ostris Full (earlier)", "VLM + VAE")]
    rows = []
    for c in cases["showcase"]:
        old = turbo[f"ostris/{c['name']}"]
        cells = [refcell(c["style"], "")]
        cells += [(shot(f"c_{a}", c["name"]), score_text(records[f"c_{a}/{c['name']}"])) for a in ("lyra", "chameleon")]
        cells.append((runs / "krea2_v4_on_turbo" / old["path"], old_text(old)))
        rows.append((ascii_name(c["style"]), c["scene"].replace("_", " "), cells))
    grid("benchC_showcase_lyra_vs_chameleon_vs_ostris.jpg", "Showcase: botanist desk and astronaut bench",
         "These four styles are in Chameleon-K2's training set, so this is not a held-out test. Ostris Full is from "
         "an earlier run.", columns, rows, cell=420)

    # blend and strength
    blend, dial = summary["bench_c"]["blend"], summary["bench_c"]["dial"]
    u10, s02 = SHOW[0], SHOW[2]
    rows = []
    for arm, name in (("c_blend_chameleon", "Blend: Chameleon-K2"), ("c_blend_lyra", "Blend: Lyra")):
        cells = [refcell(u10, "A: u10 reference")]
        cells += [(folder / r["path"], f"t {r['t']:g}  csd A {r['csd_u10']:.2f}  B {r['csd_s02']:.2f}")
                  for r in blend if r["arm"] == arm]
        cells.append(refcell(s02, "B: s02 reference"))
        rows.append((name, "u10 (vermilion and charcoal) to s02 (cerulean gouache), astronaut bench", cells))

    def times(value: float) -> str:
        return f"{value:g} = {value / strength:.2f}x"

    one = f"c_chameleon/{u10}__botanist_desk"
    cells = [refcell(u10, "u10 reference")]
    cells += [(folder / r["path"], f"{times(r['sw'])}  csd {r['csd_u10']:.2f}") for r in dial]
    cells.append((folder / records[one]["path"], f"{times(strength)}  csd {records[one]['csd']:.2f}"))
    rows.append(("Strength: u10", "botanist desk; style seen in the fit", cells))
    for style in (PROBE[1], PROBE[3]):
        steps = [("a_lora_only", 0.0), ("probe_cham/zero_s1_l0", 1.0), ("probe_cham/zero_s1.5_l0", 1.5),
                 ("probe_cham/zero_s2_l0", 2.0), (f"probe_cham/zero_lyranorm{strength:g}_l0", strength)]
        cells = [refcell(style, "reference")]
        cells += [(shot(a, style), f"{times(v)}  csd {records[f'{a}/{style}']['csd']:.2f}") for a, v in steps]
        cells.append((None, ""))
        rows.append((f"Strength: {ascii_name(style)}", "outside the fit; used to pick the strength", cells))
    grid("benchC_sref_blend_and_strength_demo.jpg", "--sref blend and strength sweep",
         f"Top two rows: blend weight t from A to B. Lower rows: Chameleon-K2 injection strength, written as absolute "
         f"value = multiple of the calibrated {strength:g} (that multiple is what --sw now sets). Only 0 to 1.0x was "
         "rendered; nothing above the calibrated strength has been tested. csd is style match to the row's reference.",
         [("", "")] * 7, rows, cell=320, label=260)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "pack":
        pack(Path(sys.argv[2]))
    elif command == "sheets":
        sheets(Path(sys.argv[2]))
    else:
        {"stage": stage, "run": run}[command]()
