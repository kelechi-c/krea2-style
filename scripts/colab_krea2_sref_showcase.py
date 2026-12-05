"""chameleon-k2 --sref showcase: 16 handpicked picture styles and 6 integer codes at --sw 1.5 on one Colab A100.

no fitting: the saved spaces are used as they are. 44 guidance-0 renders at 768, 8 steps, krea-2-turbo + ostris lora.

  prep <run>     local: crop one clean tile per reference and write cases.json
  stage          vm: weights and judges
  run            vm: picture reads, renders, judges
  sheets <run>   local: warm-paper contact sheets
"""
from __future__ import annotations

import gc
import json
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import mean
from time import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/home/tensor/Shared/Downloads/stylerefs/handpicked")
IN, OUT, PULL = Path("/content/inputs"), Path("/content/out/show"), Path("/content/out/pull")
SPACE, HUB = Path("/content/space"), Path("/hf/hub")
TURBO_REV = "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
RAW_REV = "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603"
OSTRIS_REV = "269e1e4266b89bbabdc64a4f8cebfa0b7254078a"
PROCESSOR_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SIZE, STEPS, SW = 768, 8, 1.5
FORBIDDEN = ("astronaut", "botanist", "desk", "fox", "bridge", "espresso", "lighthouse", "bicycle", "octopus", "ramen",
             "panther", "jazz")
Row = dict[str, Any]
Box = tuple[int, int, int, int] | None
START = time()

# (source file or its unique tail, short name, crop box (left, top, right, bottom), note, two scenes)
STYLES: tuple[tuple[str, str, Box, str, tuple[str, str]], ...] = (
    ("03_anime_90s_cel.png", "red night cel", None, "single artwork, full image",
     ("a suit of samurai armor displayed in a quiet cedar alcove",
      "glowing jellyfish rising through a midnight kelp forest")),
    ("dencsi_d_*.webp", "abstract impasto", (195, 258, 384, 510), "2x2 grid, bottom right quadrant",
     ("hot air balloons drifting over the valleys of Cappadocia",
      "a blacksmith hammering glowing iron as sparks fly in a dim forge")),
    ("*_01-30-22-helium.png", "chalk gouache", (248, 23, 458, 345), "4x2 grid, row 1 tile 2",
     ("a Venetian glassblower shaping molten amber glass beside the furnace",
      "a vintage red Lisbon tram climbing a narrow street in the rain")),
    ("*_01-30-42-helium.png", "retro cel scenery", (245, 31, 455, 353), "4x2 grid, row 1 tile 2",
     ("a deep-sea diver inspecting a sunken brass astrolabe on the seabed",
      "a sourdough baker dusting round loaves in a sunlit stone bakery")),
    ("*_01-30-49-helium.png", "surreal pastel blue", (253, 23, 463, 345), "4x2 grid, row 1 tile 2",
     ("a grand pipe organ inside a sunlit cathedral",
      "a gondola gliding past crumbling ochre palazzos")),
    ("*_01-31-20-helium.png", "blue noir photo", (462, 14, 671, 336), "4x2 grid, row 1 tile 3",
     ("a snow leopard resting on a slab of slate in misty Himalayan peaks",
      "a street violinist playing under autumn ginkgo trees")),
    ("*_01-31-29-helium.png", "soft pastel", (244, 18, 454, 340), "4x2 grid, row 1 tile 2",
     ("a cellist practicing alone in an empty sunlit conservatory",
      "a tailor's cutting table with silk bolts and brass shears")),
    ("*_01-33-25-helium.png", "red black ink", (239, 18, 449, 340), "4x2 grid, row 1 tile 2",
     ("a potter throwing a tall cobalt vase on a wheel",
      "a humpback whale breaching beneath the northern lights")),
    ("*_01-33-33-helium.png", "geometric poster", (238, 14, 448, 336), "4x2 grid, row 1 tile 2",
     ("a spiral staircase winding through a sunlit greenhouse library",
      "a vintage yellow biplane flying over terraced vineyards")),
    ("*_01-34-50-helium.png", "crimson toile", (462, 20, 672, 340), "4x2 grid, row 1 tile 3",
     ("a koi pond under weeping willow blossoms",
      "a steam locomotive crossing a snowy stone viaduct")),
    ("*_01-55-49-helium.png", "red teal blur", (236, 13, 446, 335), "4x2 grid, row 1 tile 2",
     ("a surfer carrying a board across a misty black sand beach",
      "a desert astronomer beside a large copper telescope")),
    ("*_17-59-22-helium.png", "lilac ink sketch", (0, 0, 418, 655), "two panels, left illustration only",
     ("a street cat napping on warm Mediterranean roof tiles",
      "a rooftop cinema screen overlooking a city at twilight")),
    ("*_17-59-36-helium.png", "saturated portrait", (0, 0, 442, 653), "single artwork, right edge sliver trimmed",
     ("a Marrakech spice stall with pyramids of saffron and pomegranates",
      "an owl perched on a gothic stone gargoyle")),
    ("*_18-01-52-helium.png", "flat sport comic", (7, 7, 955, 541), "single artwork, black frame trimmed",
     ("a desert caravan of camels passing under wind-carved sandstone arches",
      "a Kyoto wooden bathhouse with rising steam")),
    ("summer-sunset-walk.png", "faceted sunset", None, "single artwork, full image",
     ("an antique apothecary wall lined with glass bottles and wooden drawers",
      "a timber treehouse glowing with paper lanterns in a redwood forest")),
    ("tensorian_summer_light_*.png", "summer linework", None, "single artwork, full image",
     ("an alpine cable car gliding above a sea of clouds and peaks",
      "a lone sailboat in a bioluminescent fjord at night")),
)
CODES: tuple[tuple[int, tuple[str, str]], ...] = (
    (80801, ("a beekeeper lifting a dripping honeycomb frame in an orchard",
             "a clockmaker repairing a brass pocket watch under a magnifying glass")),
    (515099, ("wild horses galloping across a shallow Icelandic river",
              "an old windmill above rows of red tulips under a wide sky")),
    (902104, ("a flamenco dancer spinning in a tiled courtyard",
              "a red kayak drifting through a mangrove channel")),
    (1415926, ("a stag standing in a birch forest at first light",
               "a vintage carousel turning in a quiet town square")),
    (333777, ("a cliffside monastery with prayer flags above a deep gorge",
              "a fisherman mending nets on a wooden jetty")),
    (884210, ("tea pickers with woven baskets on terraced hillside rows",
              "ice skaters circling a frozen canal beside tall narrow houses")),
)


def say(message: str) -> None:
    """Flush a timestamped progress line."""
    print(f"[{time() - START:7.1f}s] {message}", flush=True)


def write(path: Path, value: Any) -> None:
    """Atomically write a json receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def cases() -> tuple[list[Row], list[Row]]:
    """The 32 picture cases and 12 code cases, with pinned seeds; prompts checked for repeats and banned subjects."""
    picture = [dict(name=f"s{i + 1:02d}_{k + 1}", style=f"s{i + 1:02d}", label=label, caption=scene,
                    scene=k + 1, seed=6001 + 2 * i + k)
               for i, (_, label, _, _, scenes) in enumerate(STYLES) for k, scene in enumerate(scenes)]
    code = [dict(name=f"code{c}_{k + 1}", code=c, caption=scene, scene=k + 1, seed=7001 + 2 * i + k)
            for i, (c, scenes) in enumerate(CODES) for k, scene in enumerate(scenes)]
    captions = [r["caption"] for r in picture + code]
    words = {w.strip(".,'").lower() for c in captions for w in c.replace("-", " ").split()}
    banned = [w for w in FORBIDDEN if w in words or f"{w}s" in words]
    if (len(picture), len(code), len(set(captions))) != (32, 12, 44) or banned or not all(c.isascii() for c in captions):
        raise ValueError(f"bad prompt set: {len(set(captions))} unique, banned {banned}")
    return picture, code


def prep(run: Path) -> None:
    """Save the exact reference pngs fed to --sref-image."""
    from PIL import Image

    (run / "refs").mkdir(parents=True, exist_ok=True)
    refs, used = [], set()
    for i, (pattern, label, box, note, _) in enumerate(STYLES):
        found = list(SOURCE.glob(pattern))
        if len(found) != 1:
            raise ValueError(f"{pattern}: {found}")
        used.add(found[0].name)
        with Image.open(found[0]) as image:
            full = image.convert("RGB")
        crop = full.crop(box) if box else full
        path = run / "refs" / f"s{i + 1:02d}.png"
        crop.save(path)
        refs.append(dict(style=f"s{i + 1:02d}", label=label, source=str(found[0]), source_size=full.size, crop_box=box,
                         size=crop.size, note=note, source_sha256=sha256(found[0].read_bytes()).hexdigest()))
    if used != {p.name for p in SOURCE.iterdir()}:
        raise ValueError("the style list does not cover the folder exactly")
    picture, code = cases()
    write(run / "cases.json", dict(refs=refs, picture=picture, code=code))
    print(f"prepared {len(refs)} references, {len(picture)} + {len(code)} cases")


def snapshot(repo: str, rev: str) -> Path:
    """Local hub snapshot directory."""
    return HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev


def stage() -> None:
    """Download everything the run needs, in parallel."""
    from huggingface_hub import hf_hub_download, snapshot_download

    token = Path("/hf/token").read_text().strip()
    jobs = (("krea/Krea-2-Turbo", TURBO_REV, ["model_index.json", "scheduler/*", "transformer/*"]),
            ("krea/Krea-2-Raw", RAW_REV, ["text_encoder/*", "tokenizer/*", "vae/*"]),
            ("Qwen/Qwen3-VL-4B-Instruct", PROCESSOR_REV, ["*.json", "merges.txt"]),
            ("tomg-group-umd/CSD-ViT-L", None, ["pytorch_model.bin"]),
            ("facebook/dinov2-base", None, ["*.json", "*.safetensors"]),
            ("openai/clip-vit-large-patch14", None, ["*.json", "*.txt", "model.safetensors"]))

    def fetch(job: tuple[str, str | None, list[str]]) -> None:
        repo, rev, patterns = job
        snapshot_download(repo, revision=rev, allow_patterns=patterns, token=token, cache_dir=HUB)
        say(f"stage {repo} done")

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(fetch, jobs))
    turbo, raw = snapshot("krea/Krea-2-Turbo", TURBO_REV), snapshot("krea/Krea-2-Raw", RAW_REV)
    for name in ("text_encoder", "tokenizer", "vae"):
        if not (turbo / name).exists():
            (turbo / name).symlink_to(raw / name, target_is_directory=True)
    hf_hub_download("ostris/krea2_turbo_style_reference", "krea2_style_reference.safetensors", revision=OSTRIS_REV,
                    local_dir=IN / "adapters", token=token)
    say("stage done")


def bundle(phase: str, packed: set[Path]) -> None:
    """Tar the new outputs into parts under 24 mb, then mark them ready for the laptop to pull."""
    files = [p for p in sorted(OUT.rglob("*")) if p.is_file() and (p not in packed or p.suffix == ".json")]
    PULL.mkdir(parents=True, exist_ok=True)
    archive = PULL / f"{phase}.tar"
    with tarfile.open(archive, "w") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(OUT)))
            packed.add(path)
    parts = []
    with archive.open("rb") as stream:
        while chunk := stream.read(24 * 1024 * 1024):
            part = PULL / f"{phase}.tar.{len(parts):03d}"
            part.write_bytes(chunk)
            parts.append(f"{part.name} {sha256(chunk).hexdigest()}")
    archive.unlink()
    write(PULL / f"{phase}.done.json", parts)
    say(f"bundled {phase}: {len(files)} files, {len(parts)} parts")


def run() -> None:
    """Read the 16 pictures, render 44 images, score them."""
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(ROOT / "src"))
    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cuda = torch.device("cuda")
    spec = json.loads((IN / "cases.json").read_text())
    picture, code = cases()
    if [r["caption"] for r in picture + code] != [r["caption"] for r in spec["picture"] + spec["code"]]:
        raise RuntimeError("cases.json does not match the script")
    turbo = str(snapshot("krea/Krea-2-Turbo", TURBO_REV))
    processor = str(snapshot("Qwen/Qwen3-VL-4B-Instruct", PROCESSOR_REV))
    lora = str(IN / "adapters/krea2_style_reference.safetensors")

    def rgb(path: Path) -> Any:
        with Image.open(path) as image:
            return image.convert("RGB")

    refs = {r["style"]: rgb(IN / "refs" / f"{r['style']}.png") for r in spec["refs"]}
    variant, default = ks.load_space(SPACE, "variant"), ks.load_space(SPACE, "default")
    if variant.encode is None or not ks.space_path(SPACE, ks.DEFAULT_FILE).exists():
        raise RuntimeError("space files missing")
    gpu = torch.cuda.get_device_properties(0)
    config: Row = dict(
        platform="colab", gpu=gpu.name, total_gib=gpu.total_memory / 2**30, model="krea/Krea-2-Turbo",
        model_revision=TURBO_REV, raw_revision_encoder_vae=RAW_REV, ostris_revision=OSTRIS_REV,
        processor_revision=PROCESSOR_REV, dtype="bf16", stats_dtype="fp32", resolution=SIZE, steps=STEPS,
        guidance_scale=0.0, sw=SW, loosen=dict(variant=variant.loosen, default=default.loosen),
        calibrated_strength=dict(variant=variant.strength, default=default.strength),
        picture_read="256x384 lanczos (non-square references are squashed), variant space",
        spaces_sha256={n: sha256(ks.space_path(SPACE, n).read_bytes()).hexdigest()
                       for n in (ks.SPACE_FILE, ks.IMAGE_FILE, ks.DEFAULT_FILE)},
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        module_sha256=sha256(Path(ks.__file__).read_bytes()).hexdigest(),
        packages={n: version(n) for n in ("torch", "diffusers", "transformers", "peft", "accelerate", "numpy")},
        judges="chameleon.judges csd / dinov2-base / clip vit-l-14, fp32, tf32 off",
        refs=spec["refs"], cases=dict(picture=picture, code=code),
    )
    write(OUT / "config.json", config)

    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    with torch.inference_mode():
        states = {s: ks.picture_states(pipe, image).cpu() for s, image in refs.items()}
        text = {r["name"]: tuple(t.cpu() for t in pipe.encode_prompt(r["caption"], None, 1, 512, cuda))
                for r in picture + code}
    say(f"encoded {len(states)} pictures and {len(text)} prompts")
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()

    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights(lora, adapter_name="ostris")
    dit.enable_adapters()
    say("dit and lora loaded")

    styles: dict[str, Any] = {}
    reads: dict[str, Row] = {}
    with torch.inference_mode():
        for key, state in states.items():
            tokens = ks.style_tokens(dit, state[None].to(cuda))[0].cpu().numpy()
            read = ks.sref_from_tokens(variant, tokens, SW, search=0)
            styles[key] = read.block
            reads[key] = dict(block_norm=float(np.linalg.norm(read.block.tokens)))
    for value, _ in CODES:
        styles[str(value)] = ks.sref_from_code(default, value, SW)
        reads[str(value)] = dict(block_norm=float(np.linalg.norm(styles[str(value)].tokens)))

    def draw(case: Row) -> Row:
        folder = "picture" if "style" in case else "code"
        path = OUT / "renders" / folder / f"{case['name']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        embeds, mask = (t.to(cuda) for t in text[case["name"]])
        torch.cuda.synchronize()
        begin = time()
        image = ks.sample(pipe, embeds, mask, case["seed"], styles[case.get("style") or str(case["code"])], SIZE, STEPS)
        torch.cuda.synchronize()
        seconds = time() - begin
        if image.size != (SIZE, SIZE):
            raise RuntimeError(f"unexpected size {image.size}")
        image.save(path)
        say(f"render {case['name']} {seconds:.1f}s")
        return case | dict(path=str(path.relative_to(OUT)), latency_s=seconds)

    packed: set[Path] = set()
    first = [draw(r) for r in picture]
    second = [draw(r) for r in code]
    write(OUT / "records.json", dict(picture=first, code=second, reads=reads))
    bundle("renders", packed)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges = Judges()
    rows = first + second
    images = [rgb(OUT / r["path"]) for r in rows]
    names = list(refs)
    emb = {j: judges.embed(j, images, bs=8) for j in ("csd", "dino")}
    ref_emb = {j: judges.embed(j, [refs[s] for s in names], bs=8) for j in ("csd", "dino")}
    clip, captions = judges.embed("clip", images, bs=8), judges.text([r["caption"] for r in rows])
    for i, r in enumerate(rows):
        r["clip_t"] = float(clip[i] @ captions[i])
    for i, r in enumerate(first):
        k = names.index(r["style"])
        for j in ("csd", "dino"):
            r[j] = float(emb[j][i] @ ref_emb[j][k])
            r[f"{j}_other_refs"] = float(mean(float(emb[j][i] @ ref_emb[j][m]) for m in range(len(names)) if m != k))

    def over(keys: tuple[str, ...]) -> Row:
        return {k: mean(r[k] for r in first) for k in keys} | dict(n=len(first))

    sims = {j: (emb[j][len(first):] @ emb[j][len(first):].T).numpy() for j in ("csd", "dino")}
    pairs = list(combinations(range(len(second)), 2))
    within = [(i, j) for i, j in pairs if second[i]["code"] == second[j]["code"]]
    between = [(i, j) for i, j in pairs if second[i]["code"] != second[j]["code"]]
    per_code = {str(second[i]["code"]): dict(
        within_csd=float(sims["csd"][i, j]), within_dino=float(sims["dino"][i, j]),
        clip_t=mean((second[i]["clip_t"], second[j]["clip_t"]))) for i, j in within}
    summary: Row = dict(
        sw=SW,
        handpicked=over(("csd", "dino", "clip_t", "latency_s", "csd_other_refs", "dino_other_refs")),
        per_style={s: dict(label=next(r["label"] for r in first if r["style"] == s),
                           **{k: mean(r[k] for r in first if r["style"] == s)
                              for k in ("csd", "dino", "clip_t", "csd_other_refs", "dino_other_refs")})
                   for s in names},
        random_codes=dict(
            n=len(second), clip_t=mean(r["clip_t"] for r in second), latency_s=mean(r["latency_s"] for r in second),
            note="codes have no reference: csd and dino are between a code's two scenes, with different-code pairs as "
                 "the floor",
            **{f"{label}_{j}": float(mean(float(sims[j][a, b]) for a, b in chosen))
               for label, chosen in (("within", within), ("between", between)) for j in ("csd", "dino")},
            per_code=per_code),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, gpu=gpu.name, wall_s=time() - START,
        renders=len(rows), status="complete",
    )
    write(OUT / "records.json", dict(picture=first, code=second, reads=reads))
    write(OUT / "summary.json", summary)
    say(f"summary handpicked {summary['handpicked']}")
    say(f"summary codes { {k: v for k, v in summary['random_codes'].items() if k not in ('per_code', 'note')} }")
    bundle("final", packed)
    say("done all")


# ---- sheets --------------------------------------------------------------------------------------------------------

PAPER, INK, MUTED = (246, 242, 234), (38, 34, 30), (112, 104, 94)
TILE, MARGIN, GUTTER = 512, 64, 36


def sheets(folder: Path) -> None:
    """Airy contact sheets: at most four rows, large tiles, ascii labels that are never clipped."""
    from PIL import Image, ImageDraw, ImageFont

    spec = json.loads((folder / "cases.json").read_text())
    records = json.loads((folder / "records.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())

    def font(size: int, bold: bool = False) -> Any:
        name = f"SF-Pro-Display-{'Bold' if bold else 'Regular'}.otf"
        return ImageFont.truetype(str(Path.home() / ".local/share/fonts/sf" / name), size)

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def wrap(text: str, face: Any, width: int, lines: int) -> list[str]:
        if not text.isascii():
            raise ValueError(f"non-ascii label: {text!r}")
        out, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and probe.textlength(trial, font=face) > width:
                out.append(line)
                line = word
            else:
                line = trial
        out.append(line)
        if len(out) > lines or any(probe.textlength(s, font=face) > width for s in out):
            raise ValueError(f"label does not fit {width}px x {lines} lines: {text!r}")
        return out

    def put(draw: Any, x: int, y: int, text: str, face: Any, fill: tuple[int, int, int], width: int,
            lines: int = 1, leading: int = 30) -> None:
        for i, line in enumerate(wrap(text, face, width, lines)):
            draw.text((x, y + i * leading), line, font=face, fill=fill)

    def paste(sheet: Any, path: Path, x: int, y: int) -> None:
        with Image.open(path) as image:
            im = image.convert("RGB")
        scale = TILE / max(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
        sheet.paste(im, (x + (TILE - im.width) // 2, y + (TILE - im.height) // 2))

    def canvas(columns: int, rows: int, row_head: int, below: int, title: str, note: str) -> tuple[Any, Any, int]:
        width = 2 * MARGIN + columns * TILE + (columns - 1) * GUTTER
        notes = wrap(note, font(21), width - 2 * MARGIN, 4)
        top = MARGIN + 62 + 29 * len(notes) + 44
        height = top + rows * (row_head + TILE + below) + (rows - 1) * GUTTER + MARGIN
        sheet = Image.new("RGB", (width, height), PAPER)
        draw = ImageDraw.Draw(sheet)
        put(draw, MARGIN, MARGIN, title, font(40, True), INK, width - 2 * MARGIN)
        for i, line in enumerate(notes):
            draw.text((MARGIN, MARGIN + 62 + 29 * i), line, font=font(21), fill=MUTED)
        return sheet, draw, top

    def save(sheet: Any, name: str) -> None:
        sheet.save(folder / name, quality=93, optimize=True)
        print(f"wrote {folder / name} {sheet.size}")

    picture = {r["name"]: r for r in records["picture"]}
    refs = {r["style"]: r for r in spec["refs"]}
    order = list(refs)
    for page in range(4):
        chosen = order[page * 4: page * 4 + 4]
        row_head, below = 52, 108
        sheet, draw, top = canvas(
            3, len(chosen), row_head, below, f"Chameleon-K2 --sref-image, handpicked styles {page + 1} of 4",
            "--sw 1.5, Krea-2-Turbo + Ostris LoRA, 768px, 8 steps. Reference crop, then two new scenes. CSD = style match "
            "to the reference (higher is better). DINO = content similarity to the reference (lower is better). CLIP-T = "
            "prompt match (higher is better).")
        for j, style in enumerate(chosen):
            y = top + j * (row_head + TILE + below + GUTTER)
            m = summary["per_style"][style]
            put(draw, MARGIN, y, f"Style {style[1:]}  {refs[style]['label']}", font(30, True), INK, TILE * 2)
            xs = [MARGIN + k * (TILE + GUTTER) for k in range(3)]
            paste(sheet, folder / "refs" / f"{style}.png", xs[0], y + row_head)
            text_y = y + row_head + TILE + 12
            put(draw, xs[0], text_y, "Reference", font(23, True), INK, TILE)
            put(draw, xs[0], text_y + 32, f"mean: CSD {m['csd']:.2f} | DINO {m['dino']:.2f} | CLIP-T {m['clip_t']:.2f}",
                font(21), MUTED, TILE)
            for k in (1, 2):
                r = picture[f"{style}_{k}"]
                paste(sheet, folder / r["path"], xs[k], y + row_head)
                put(draw, xs[k], text_y, r["caption"], font(21), INK, TILE, lines=2, leading=27)
                put(draw, xs[k], text_y + 62, f"CSD {r['csd']:.2f} | DINO {r['dino']:.2f} | CLIP-T {r['clip_t']:.2f}",
                    font(21), MUTED, TILE)
        save(sheet, f"handpicked_sheet_{page + 1:02d}.jpg")

    code = {r["name"]: r for r in records["code"]}
    values = [str(c) for c, _ in CODES]
    for page in range(2):
        chosen = values[page * 3: page * 3 + 3]
        row_head, below = 96, 100
        sheet, draw, top = canvas(
            2, len(chosen), row_head, below, f"Random --sref codes, {page + 1} of 2",
            "--sw 1.5, default space, 768px, 8 steps. Each row is one integer code on two unrelated scenes. A code has no "
            "reference image: the row numbers compare its two renders (CSD = shared style, DINO = shared content).")
        for j, value in enumerate(chosen):
            y = top + j * (row_head + TILE + below + GUTTER)
            m = summary["random_codes"]["per_code"][value]
            put(draw, MARGIN, y, f"--sref {value}", font(46, True), INK, TILE * 2)
            put(draw, MARGIN, y + 56, f"between the two scenes: CSD {m['within_csd']:.2f} | DINO {m['within_dino']:.2f}",
                font(21), MUTED, TILE * 2)
            for k in (1, 2):
                r = code[f"code{value}_{k}"]
                x = MARGIN + (k - 1) * (TILE + GUTTER)
                paste(sheet, folder / r["path"], x, y + row_head)
                text_y = y + row_head + TILE + 12
                put(draw, x, text_y, r["caption"], font(21), INK, TILE, lines=2, leading=27)
                put(draw, x, text_y + 60, f"CLIP-T {r['clip_t']:.2f}", font(21), MUTED, TILE)
        save(sheet, f"random_sref_sheet_{page + 1:02d}.jpg")


if __name__ == "__main__":
    command = sys.argv[1]
    if command in ("prep", "sheets"):
        {"prep": prep, "sheets": sheets}[command](Path(sys.argv[2]))
    else:
        {"stage": stage, "run": run}[command]()
