"""Contact sheet for runpod_krea2_sref_try.py: one user reference, baseline vs k1 fisher variant, per scene.

  python scripts/krea2_sref_try_sheet.py [name]      (default magenta_drip)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from colab_krea2_sref_v2 import grid  # noqa: E402


def main(name: str) -> None:
    """Rows = scenes (sw 1.5) then the sw dial on the first scene; columns = reference, baseline, fisher."""
    run = ROOT / "runs/krea2_sref_try"
    records = json.loads((run / name / "records.json").read_text())
    ref = run / "inputs" / f"{name}.png"
    rows, seen = [], []
    for r in records["renders"]:
        if r["space"] == "baseline":
            seen.append(r)
    for r in sorted(seen, key=lambda r: (r["sw"] != 1.5, r["sw"])):
        fisher = next(x for x in records["renders"] if x["space"] == "fisher" and x["name"] == r["name"] and x["sw"] == r["sw"])
        cells = [(ref, "reference") if not rows else (None, ""),
                 (run / r["path"], f"seed {r['seed']}"), (run / fisher["path"], f"seed {fisher['seed']}")]
        rows.append((f"{r['name']}, sw {r['sw']:g}", r["caption"], cells))
    grid(run / f"{name}_baseline_vs_fisher.jpg", "One reference, new scenes: baseline vs k1 fisher variant",
         "Krea 2 Turbo + chameleon-k2 picture sref, 768 px, 8 steps, guidance 0. Same picture read, prompt and seed in "
         "each row; the two spaces inject the same norm. sw 1.5 is the showcase setting; the last two rows dial the "
         "first scene to sw 1.0 and 2.0.",
         [("Reference", ""), ("baseline (sref v2)", "current default"), ("k1 fisher variant", "refit on krea-only styles")],
         rows, cell=340, label=250)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "magenta_drip")
