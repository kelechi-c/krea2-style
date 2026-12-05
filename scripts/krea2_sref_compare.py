"""Image -> style on krea 2 turbo, 12 locked styles: lyra, ostris, chameleon-k2 sref v1 and the current baseline (v2).

laptop only, no gpu: every render and score already exists, all on the same reference, prompt and seed per style
(768 px, 8 steps, guidance 0).
  lyra      lyraaaa/krea2-sref-adapter sref_image + variant, strength 6, stock turbo      runs/krea2_sref (bench a)
  ostris    ostris/krea2_turbo_style_reference, full vlm + vae reference, a100 rerender  runs/krea2_v4_on_turbo
  sref v1   chameleon-k2 first fisher space, turbo + ostris lora, 108 tokens            runs/krea2_sref (bench a)
  sref v2   current baseline: variant space at sw 1.35, same recipe                    runs/krea2_sref (bench_a_v2)
csd = style match to the reference (higher is better), dino = layout / object copying from it (lower is better),
clip-t = prompt match. ostris was scored in its own run with the same three judge models.
4 of the 12 styles were the probe set used to tune v1 / v2 settings; non_probe8 leaves them out.

  python scripts/krea2_sref_compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from colab_krea2_sref_v2 import grid  # noqa: E402

SREF, V4, TRY = ROOT / "runs/krea2_sref", ROOT / "runs/krea2_v4_on_turbo", ROOT / "runs/krea2_sref_try"
OUT = ROOT / "runs/krea2_sref_compare"
PROBE = {"s10_illuminated_vellum_miniature", "s04_h3_sunlit_storybook_gouache", "s17_swiss_international_poster",
         "s25_sumi_e_zen_ink_wash"}
KEYS = ("csd", "dino", "clip_t")
Row = dict[str, Any]


def read(path: Path) -> Any:
    """Json file."""
    return json.loads(path.read_text())


def table() -> tuple[list[Row], dict[str, dict[str, Row]]]:
    """Locked cases and per-method, per-style scores and render paths."""
    cases = read(SREF / "inputs/cases.json")["locked12"]
    v1, v2 = read(SREF / "summary.json")["bench_a"], read(SREF / "summary_v2.json")["bench_a_v2"]
    old, new = read(SREF / "records.json"), read(SREF / "records_v2.json")
    ostris = {r["style"]: r["ostris_on_turbo_a100_rerender"] for r in read(V4 / "summary.json")["locked12_styles"]}
    out: dict[str, dict[str, Row]] = {m: {} for m in ("none", "lyra", "ostris", "v1", "v2")}
    for c in cases:
        s, n = c["style"], c["name"]
        out["none"][s] = dict(v1["base"]["per_style"][s], path=SREF / old[f"a_base/{n}"]["path"])
        out["lyra"][s] = dict(v1["lyra"]["per_style"][s], path=SREF / old[f"a_lyra/{n}"]["path"])
        out["v1"][s] = dict(v1["chameleon"]["per_style"][s], path=SREF / old[f"a_chameleon/{n}"]["path"])
        out["v2"][s] = dict(v2["per_style"][s], path=SREF / new[f"a_chameleon_v2/{n}"]["path"])
        o = ostris[s]
        out["ostris"][s] = dict(csd=o["csd"], dino=o["dino_leakage"], clip_t=o["clip_t"], path=V4 / f"renders/ostris/{s}.png")
    scores = TRY / "locked_sw1/scores.json"
    if scores.is_file():  # fisher variant (k1 refit) + a same-pod baseline control, from runpod_krea2_sref_try.py
        for r in read(scores)["records"]:
            arm = "fisher" if r["space"] == "fisher" else "v2_control"
            out.setdefault(arm, {})[r["style"]] = dict(csd=r["csd"], dino=r["dino"], clip_t=r["clip_t"], path=TRY / r["path"])
    for rows in out.values():
        for r in rows.values():
            if not Path(r["path"]).is_file():
                raise FileNotFoundError(r["path"])
    return cases, out


def means(rows: dict[str, Row], styles: list[str]) -> Row:
    """Mean scores over the given styles."""
    return {k: mean(rows[s][k] for s in styles) for k in KEYS} | dict(n=len(styles))


def main() -> None:
    """Summary json, contact sheet and tradeoff chart."""
    cases, out = table()
    styles = [c["style"] for c in cases]
    rest = [s for s in styles if s not in PROBE]
    names = dict(none="no style (turbo)", lyra="lyra", ostris="ostris", v1="sref v1", v2="sref v2 (baseline)",
                 v2_control="v2 same-pod rerun", fisher="k1 fisher variant")
    names = {m: n for m, n in names.items() if m in out}
    summary = {m: dict(all12=means(out[m], styles), non_probe8=means(out[m], rest)) for m in out}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(dict(
        methods=names, scores=summary, probe_styles=sorted(PROBE),
        fisher_note="k1 fisher variant at sw 1.0 on the stored files (= bench a v2 strength), rendered on a runpod a40; v2_control is the baseline re-rendered there",
        latency_s_a100=dict(lyra=3.07, ostris=6.67, v1=3.48, v2=3.42, none=2.98),
        note="csd up = style match, dino down = copying, clip-t up = prompt match; ostris scored in runs/krea2_v4_on_turbo",
    ), indent=2) + "\n")

    def head(m: str) -> str:
        a = summary[m]["all12"]
        return f"{a['csd']:.3f} / {a['dino']:.3f} / {a['clip_t']:.3f}"

    order = tuple(m for m in ("none", "lyra", "ostris", "v1", "v2", "fisher") if m in out)
    columns = [("Reference", "csd / dino / clip-t")] + [(names[m], head(m)) for m in order]
    rows = []
    for c in cases:
        s = c["style"]
        label, _, tail = s.partition("_")
        cells = [(SREF / "inputs/refs" / f"{s}.png", f"seed {c['seed']}")]
        cells += [(out[m][s]["path"], f"{out[m][s]['csd']:.2f} / {out[m][s]['dino']:.2f} / {out[m][s]['clip_t']:.2f}")
                  for m in order]
        tag = " [probe]" if s in PROBE else ""
        rows.append((f"{label} {tail.replace('h3_', '').replace('_', ' ')}{tag}", c["caption"], cells))
    np8 = {m: summary[m]["non_probe8"]["csd"] for m in order[1:]}
    grid(OUT / "locked12_lyra_ostris_v1_v2.jpg", "Image to style on Krea 2 Turbo: 12 locked styles",
         "Same reference, prompt and seed in every row (768 px, 8 steps). Scores under each image: csd (style match, "
         "higher better) / dino (copying from the reference, lower better) / clip-t (prompt match). Column heads give "
         f"the means over 12. Mean csd on the 8 non-probe styles: lyra {np8['lyra']:.3f}, ostris {np8['ostris']:.3f}, "
         f"v1 {np8['v1']:.3f}, v2 {np8['v2']:.3f}"
         + (f", fisher {np8['fisher']:.3f}" if "fisher" in np8 else "") + ". Ostris is about 2x slower per image (6.7 s vs 3.4 s on an A100).",
         columns, rows, cell=300, label=250)
    chart(summary, names)


def chart(summary: Row, names: dict[str, str]) -> None:
    """Style match vs copying, one point per method (12-style means)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    fig.patch.set_facecolor("#f6f2ea")
    ax.set_facecolor("#f6f2ea")
    for m, label in names.items():
        a = summary[m]["all12"]
        hero = m == "v2"
        ax.scatter(a["dino"], a["csd"], s=90 if hero else 60, color="#c0623b" if hero else "#6f675e", zorder=3)
        ax.annotate(f"{label}\nclip-t {a['clip_t']:.3f}", (a["dino"], a["csd"]), xytext=(8, -4),
                    textcoords="offset points", fontsize=9, color="#26221e")
    ax.set_xlabel("copying from the reference (dino, lower is better)")
    ax.set_ylabel("style match (csd, higher is better)")
    ax.set_title("Krea 2 Turbo image-to-style, 12 locked styles", loc="left", fontsize=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25)
    ax.set_xlim(0.02, 0.115)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff.png")
    print(f"wrote {OUT / 'tradeoff.png'}")


if __name__ == "__main__":
    main()
