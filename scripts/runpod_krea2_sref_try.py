"""chameleon-k2 picture --sref, baseline vs the k1 fisher variant, on one RunPod A40.

baseline = the current variant space (showcase / bench a v2); fisher = the k1 fisher variant (runs/krea2_k1_space, I6).
both: turbo + ostris lora, 768 px, 8 steps, guidance 0, 256x384 picture read -> 108 tokens -> variant coords.

  try     one user reference (/content/inputs/try/<name>.png): 6 scenes at sw 1.5 + an sw dial on the first, per space
  locked  the 12 locked styles of runs/krea2_sref bench a (refs + cases at /content/inputs/locked), sw 1.0 (= bench a v2:
          the baseline file stores its 1.35x), both spaces (baseline re-render = same-pod control), scored with bench a's judges and score()

  stage   pod: showcase stage (models, lora, judges) + both spaces from the public cache repo
  run     pod: try then locked; outputs under /content/out/try
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from statistics import mean
from time import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import colab_krea2_sref_build as b  # noqa: E402
import colab_krea2_sref_showcase as sh  # noqa: E402

NAME = os.environ.get("TRY_NAME", "magenta_drip")
REF = Path(f"/content/inputs/try/{NAME}.png")
LOCKED = Path("/content/inputs/locked")
SPACES = {"baseline": Path("/content/space"), "fisher": Path("/content/space_fisher")}
CACHE = {"baseline": "ideas/inputs_space", "fisher": "k1space/space_fisher"}
OUT = Path("/content/out/try")
SCENES = (
    ("lighthouse", "a lighthouse on a rocky headland with waves breaking below", 9101),
    ("fox", "a fox curled asleep at the foot of a pine tree in deep snow", 9102),
    ("tram", "a city tram rounding a corner on a rainy evening street", 9103),
    ("portrait", "a portrait of an old fisherman in a knitted cap, looking out to sea", 9104),
    ("teacup", "a teacup and a small vase of tulips on a windowsill", 9105),
    ("sailboat", "a sailboat crossing a calm bay under a crescent moon", 9106),
)
SW, DIAL = 1.5, (1.0, 2.0)
# the baseline file already holds bench a v2's 1.35x strength (colab_krea2_sref_v2 apply), so sw 1.0 = bench a v2
SW_LOCKED = float(os.environ.get("TRY_SW_LOCKED", "1.0"))
ONLY_LOCKED = os.environ.get("TRY_ONLY_LOCKED", "0") == "1"
Row = dict[str, Any]


def stage() -> None:
    """Weights, lora and judges (showcase stage), then both spaces."""
    from huggingface_hub import snapshot_download

    sh.stage()
    token = Path("/hf/token").read_text().strip()
    cache = Path("/content/cache")
    snapshot_download("tensorkelechi/chameleon-krea2-cache", repo_type="dataset", token=token, local_dir=cache,
                      allow_patterns=[f"{p}/*" for p in CACHE.values()])
    for name, folder in SPACES.items():
        folder.mkdir(parents=True, exist_ok=True)
        for f in (cache / CACHE[name]).glob("*.npz"):
            if not (folder / f.name).exists():
                (folder / f.name).symlink_to(f)
        sh.say(f"stage space {name}: {sorted(p.name for p in folder.iterdir())}")


def run() -> None:
    """Render the user reference and the 12 locked cases with both spaces; score the locked cases."""
    import numpy as np
    import torch
    from PIL import Image

    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges

    torch.backends.cuda.matmul.allow_tf32 = True
    cuda = torch.device("cuda")
    turbo = str(sh.snapshot("krea/Krea-2-Turbo", sh.TURBO_REV))
    processor = str(sh.snapshot("Qwen/Qwen3-VL-4B-Instruct", sh.PROCESSOR_REV))
    lora = str(sh.IN / "adapters/krea2_style_reference.safetensors")

    def rgb(path: Path) -> Any:
        with Image.open(path) as image:
            return image.convert("RGB")

    cases = json.loads((LOCKED / "cases.json").read_text())["locked12"]
    refs = {NAME: rgb(REF)} | {c["style"]: rgb(LOCKED / "refs" / f"{c['style']}.png") for c in cases}
    spaces = {n: ks.load_space(p, "variant") for n, p in SPACES.items()}
    if any(s.encode is None for s in spaces.values()):
        raise RuntimeError("a variant space has no image encoder")
    prompts = {k: p for k, p, _ in SCENES} | {c["name"]: c["caption"] for c in cases}
    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel  # on sys.path after load_pipeline
    with torch.inference_mode():
        states = {k: ks.picture_states(pipe, im).cpu() for k, im in refs.items()}
        text = {k: tuple(t.cpu() for t in pipe.encode_prompt(p, None, 1, 512, cuda)) for k, p in prompts.items()}
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()
    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights(lora, adapter_name="ostris")
    dit.enable_adapters()
    with torch.inference_mode():
        tokens = {k: ks.style_tokens(dit, s[None].to(cuda))[0].cpu().numpy() for k, s in states.items()}
    z = {(n, k): ks.picture_coords(s, t) for n, s in spaces.items() for k, t in tokens.items()}
    sh.say("dit, lora and picture reads ready")

    def draw(space: str, style: str, key: str, seed: int, sw: float, folder: str) -> Row:
        block = ks.block_from_coords(spaces[space], z[space, style], sw)
        embeds, mask = (t.to(cuda) for t in text[key])
        begin = time()
        image = ks.sample(pipe, embeds, mask, seed, block, sh.SIZE, sh.STEPS)
        seconds = time() - begin
        path = OUT / folder / space / f"{key}_sw{sw:g}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        sh.say(f"render {path.relative_to(OUT)} {seconds:.1f}s")
        return dict(space=space, style=style, name=key, caption=prompts[key], seed=seed, sw=sw,
                    path=str(path.relative_to(OUT)), latency_s=seconds, block_norm=float(np.linalg.norm(block.tokens)))

    tried = [] if ONLY_LOCKED else [draw(n, NAME, k, seed, sw, NAME) for n in spaces for k, _, seed in SCENES
             for sw in ((SW, *DIAL) if k == SCENES[0][0] else (SW,))]
    if tried:
        (OUT / NAME / "records.json").write_text(json.dumps(dict(
            reference=REF.name, strength={n: s.strength for n, s in spaces.items()}, size=sh.SIZE, steps=sh.STEPS,
            guidance=0.0, renders=tried), indent=2) + "\n")
    locked = [draw(n, c["style"], c["name"], c["seed"], SW_LOCKED, f"locked_sw{SW_LOCKED:g}") for n in spaces for c in cases]

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    b.OUT = OUT
    scored = b.score(Judges(), locked, refs)
    summary = {n: {k: mean(r[k] for r in scored if r["space"] == n) for k in ("csd", "dino", "clip_t", "latency_s")}
               for n in spaces}
    out = dict(sw=SW_LOCKED, summary=summary, records=scored,
               note="baseline here is a same-pod re-render of bench a v2 (runs/krea2_sref summary_v2 bench_a_v2)")
    (OUT / f"locked_sw{SW_LOCKED:g}" / "scores.json").write_text(json.dumps(out, indent=2) + "\n")
    sh.say(f"locked12 {json.dumps(summary)}")
    sh.say("done all")


if __name__ == "__main__":
    {"stage": stage, "run": run}[sys.argv[1]]()
