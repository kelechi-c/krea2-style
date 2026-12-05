"""plain-label sheets, index.md and tradeoff chart of the steering run, from runs/krea2_steer/records_scored.json and summary.json.

image renders come from the hf cache repo (steer/renders), code renders from runs/krea2_steer/renders_code. no gpu.
  python scripts/steer_chart.py <hf steer dir> <refs12 dir>
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).resolve().parents[1] / "runs/krea2_steer"
SIDE = {"n": "neurons", "s": "latents"}
PART = {"content": "content off", "style": "style x1.5", "both": "both edits"}
SMALL = ImageFont.load_default(size=13)
FONT = ImageFont.load_default(size=15)
LEGEND = ("baseline = no edit. neurons = units of the txt_in hidden layer; latents = sparse-autoencoder features of the txt_in output. "
          "content off = the 500 most content-selective units zeroed (neurons: set to their mean); style x1.5 = the style-selective units scaled by 1.5; "
          "both edits = both; random = the same number of randomly chosen units. csd = style match, higher is better; dino = copying, lower is better")


def label(arm: str) -> str:
    """Plain label of an arm key such as s_rand_style."""
    if arm == "none":
        return "baseline"
    side, _, what = arm.partition("_")
    rand = what.startswith("rand_")
    return ("random " if rand else "") + f"{SIDE[side]}: {PART[what.removeprefix('rand_')]}"


def wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap to a pixel width."""
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    out, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and probe.textlength(trial, font=SMALL) > width:
            out.append(line)
            line = word
        else:
            line = trial
    return out + [line]


def page(file: Path, rows: list[tuple[str, Path | None]], arms: list[str], by: dict, root: Path, note: str, scores: bool = True) -> None:
    """Reference (if any) at the left of each row, one render per arm across, small scores under each render."""
    tile, gap, head = 256, 10, 30
    lead = 1 if any(ref for _, ref in rows) else 0
    width = gap + (len(arms) + lead) * (tile + gap)
    lines = wrap(note, width - 2 * gap)
    body = head + len(rows) * (tile + 22 + gap)
    sheet = Image.new("RGB", (width, body + 8 + 17 * len(lines)), "white")
    draw = ImageDraw.Draw(sheet)
    if lead:
        draw.text((gap, 6), "reference", font=FONT, fill="black")
    for k, a in enumerate(arms):
        draw.text((gap + (k + lead) * (tile + gap), 6), label(a), font=FONT, fill="black")
    for j, (name, ref) in enumerate(rows):
        y = head + j * (tile + 22 + gap)
        if ref:
            with Image.open(ref) as im:
                sheet.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (gap, y))
        for k, a in enumerate(arms):
            r = by.get((a, name))
            if r is None or not (root / r["path"]).exists():
                continue
            x = gap + (k + lead) * (tile + gap)
            with Image.open(root / r["path"]) as im:
                sheet.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
            text = f"csd {r['csd']:.3f}  dino {r['dino']:.3f}" if "csd" in r else f"clip-t {r['clip_t']:.3f}"
            draw.text((x, y + tile + 3), text, font=SMALL, fill="#555555")
    for i, line in enumerate(lines):
        draw.text((gap, body + 4 + 17 * i), line, font=SMALL, fill="#555555")
    file.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(file, quality=90, optimize=True)


def sheets(hf: Path, refs: Path) -> None:
    """One sheet per style and arm family (images) and per code (latent arms); index.md with a glossary."""
    records = json.loads((D / "records_scored.json").read_text())
    by = {(r["arm"], r["name"]): r for r in records}
    out = D / "sheets"
    index = ["# steering sheets", "", f"glossary: {LEGEND}", "", "image sheets: reference at the left, one row per prompt (sw 1.5, seed A)", ""]
    arms = {"neurons": ["none"] + [f"n_{a}" for a in ("content", "style", "both", "rand_content", "rand_style", "rand_both")],
            "latents": ["none"] + [f"s_{a}" for a in ("content", "style", "both", "rand_content", "rand_style", "rand_both")]}
    styles = sorted({r["style"] for r in records if r["kind"] == "image"})
    for style in styles:
        rows = [(f"image__{style}__{p}__sw1.5__r0", refs / f"{style}.png") for p in ("locked", "lighthouse")]
        for fam, a in arms.items():
            page(out / f"image_{style}_{fam}.jpg", rows, a, by, hf / "steer", LEGEND)
            index.append(f"- sheets/image_{style}_{fam}.jpg: {style.split('_', 1)[1].replace('_', ' ')}, {fam} edits vs baseline")
    index += ["", "code sheets: one row per prompt; under each render clip-t (no reference exists for a code)", ""]
    codes = sorted({r["code"] for r in records if r["kind"] == "code"}, key=lambda c: (c != 271828, c))
    for code in codes:
        prompts = sorted({r["prompt"] for r in records if r["kind"] == "code" and r["code"] == code})
        rows = [(f"code__{code}__{p}__sw1.5__r0", None) for p in prompts]
        page(out / f"code_{code}.jpg", rows, arms["latents"], by, D, LEGEND)
        index.append(f"- sheets/code_{code}.jpg: code {code}" + (" (the copying code)" if code == 271828 else "") + ", latent edits vs baseline")
    (D / "index.md").write_text("\n".join(index) + "\n")


def chart() -> None:
    """Two panels: image path (csd vs dino to the reference) and code path (within-code csd vs dino); plain labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = json.loads((D / "summary.json").read_text())["arms"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), dpi=140)
    for a, r in arms.items():
        if a in ("s_noop", "s_recon"):
            continue
        for k, (key, x, y) in enumerate((("image", "csd", "dino"), ("code", "within_csd", "within_dino"))):
            if key in r:
                v = r[key]
                rand = "rand" in a
                c = "k" if a == "none" else "#c4552d" if a.startswith("s_") else "#4a5560"
                ax[k].scatter(v[x], v[y], c="none" if rand else c, edgecolors=c, marker="*" if a == "none" else "o",
                              s=140 if a == "none" else 60, linewidths=1.6)
                ax[k].annotate(label(a), (v[x], v[y]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax[0].set(xlabel="csd to the reference (higher = more style)", ylabel="dino to the reference (lower = less copying)",
              title="image path, 36 cells (hollow = random units)")
    ax[1].set(xlabel="within-code csd (style consistency)", ylabel="within-code dino (content leak)",
              title="code path, 7 codes x 2 prompts (hollow = random units)")
    for x in ax:
        x.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(D / "tradeoff.png")


if __name__ == "__main__":
    sheets(Path(sys.argv[1]), Path(sys.argv[2]))
    chart()
