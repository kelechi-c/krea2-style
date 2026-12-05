"""tradeoff chart (csd vs dino per arm, controls hollow) and the code contact sheet from runs/krea2_steer/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

D = Path(__file__).resolve().parents[1] / "runs/krea2_steer"


def colour(arm: str) -> str:
    """Terracotta for sae arms, slate for neuron arms."""
    return "#c4552d" if arm.startswith("s_") else "#4a5560"


def chart() -> None:
    """Two panels: image path (csd vs dino to ref) and code path (within-code csd vs dino)."""
    arms = json.loads((D / "summary.json").read_text())["arms"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)
    for a, r in arms.items():
        if a in ("s_noop", "s_recon"):
            continue
        for k, (key, x, y) in enumerate((("image", "csd", "dino"), ("code", "within_csd", "within_dino"))):
            if key in r:
                v = r[key]
                ax[k].scatter(v[x], v[y], c="k" if a == "none" else "none" if "rand" in a else colour(a), edgecolors="k" if a == "none" else colour(a),
                              marker="*" if a == "none" else "o", s=140 if a == "none" else 60, linewidths=1.6)
                ax[k].annotate(a, (v[x], v[y]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax[0].set(xlabel="csd to reference (higher = more style)", ylabel="dino to reference (lower = less copying)",
              title="image path: 36 cells, seed A (hollow = random control)")
    ax[1].set(xlabel="within-code csd (style consistency)", ylabel="within-code dino (content leak)",
              title="code path: 7 codes x 2 prompts (hollow = random control)")
    for x in ax:
        x.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(D / "tradeoff.png")


def code_sheet() -> None:
    """Rows = codes (fox prompt, seed A), columns = none + sae arms."""
    arms = ["none", "s_content", "s_style", "s_both", "s_rand_content", "s_rand_style", "s_rand_both"]
    codes = sorted({p.name.split("__")[1] for p in (D / "renders_code/none").glob("code__*__fox__*")})
    t = 150
    sheet = Image.new("RGB", (12 + len(arms) * (t + 6), 30 + len(codes) * (t + 18)), (246, 242, 234))
    d = ImageDraw.Draw(sheet)
    for k, a in enumerate(arms):
        d.text((12 + k * (t + 6), 8), a, fill=(38, 34, 30))
    for j, c in enumerate(codes):
        for k, a in enumerate(arms):
            with Image.open(D / f"renders_code/{a}/code__{c}__fox__sw1.5__r0.png") as im:
                sheet.paste(im.convert("RGB").resize((t, t)), (12 + k * (t + 6), 28 + j * (t + 18)))
        d.text((12, 28 + j * (t + 18) + t + 2), f"code {c}, fox, sw 1.5", fill=(112, 104, 94))
    sheet.save(D / "steer_codes.jpg", quality=88)


if __name__ == "__main__":
    chart()
    code_sheet()
