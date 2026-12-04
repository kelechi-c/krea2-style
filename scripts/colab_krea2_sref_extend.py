"""Second calibration pass in the same session: the first grid peaked at its largest strength.

reads the first pass's space and records, probes higher strengths on both anchors with the same rule, then re-renders
only the chameleon arms (bench a, b, c). the build script now carries the full grid, so a fresh run needs one pass.
"""
from __future__ import annotations

import gc
import shutil

import colab_krea2_sref_build as b


def main() -> None:
    import numpy as np
    import torch

    from chameleon import krea2_sref as ks
    from chameleon.judges import Judges
    from ostris_krea2_edit_pipeline import Krea2Transformer2DModel

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cuda = torch.device("cuda")
    cases = b.read(b.IN / "cases.json")
    summary, records = b.read(b.OUT / "summary.json"), b.read(b.OUT / "records.json")
    turbo = str(b.snapshot("krea/Krea-2-Turbo", b.TURBO_REV))
    processor = str(b.snapshot("Qwen/Qwen3-VL-4B-Instruct", b.PROCESSOR_REV))
    lora = str(b.IN / "adapters/krea2_style_reference.safetensors")
    refs = {c["style"]: b.rgb(b.IN / "refs" / f"{c['style']}.png") for c in cases["locked12"] + cases["showcase"]}

    pipe = ks.load_pipeline(turbo, processor=processor, transformer=False)
    with torch.inference_mode():
        states = {s: ks.picture_states(pipe, im).cpu() for s, im in refs.items()}
        text = {c["name"]: pipe.encode_prompt(c["caption"], None, 1, 512, cuda)
                for c in cases["locked12"] + cases["showcase"]}
        text |= {k: pipe.encode_prompt(p, None, 1, 512, cuda) for k, (p, _) in b.PROMPTS.items()}
        text = {k: (e.cpu(), m.cpu()) for k, (e, m) in text.items()}
    pipe.text_encoder = None
    pipe._vl_processor = None
    gc.collect()
    torch.cuda.empty_cache()
    dit = Krea2Transformer2DModel.from_pretrained(
        turbo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    pipe.transformer = dit
    pipe.load_lora_weights(lora, adapter_name="ostris")
    with torch.inference_mode():
        ref_x = {s: ks.style_tokens(dit, v[None].to(cuda))[0].flatten().cpu().numpy() for s, v in states.items()}
    space = ks.load_space(b.OUT / "space")
    judges = Judges()
    b.say("probe extension loaded")

    def draw(arm, key, text_key, seed, style, on, extra):
        return b.render(pipe, ks, text[text_key], arm, key, seed, style, on, extra)

    def keep(rows):
        for r in rows:
            records[f"{r['arm']}/{r['name']}"] = r
        b.write(b.OUT / "records.json", records)

    def judged(rows):
        scored = b.score(judges, rows, refs)
        keep(scored)
        return scored

    def locked(case):
        return dict(style=case["style"], caption=case["caption"])

    def chameleon(style, sw, loosen):
        return ks.block_from_coords(space, ks.picture_coords(space, ref_x[style]), sw, loosen)

    # the reload must reproduce a first-pass render before anything is compared against it
    case = cases["locked12"][0]
    old = records[f"a_chameleon/{case['name']}"]
    first = dict(summary["probe"]["setting"])
    again = draw("warmup", "repro", case["name"], case["seed"], chameleon(case["style"], 1.0, first["loosen"]), True, {})
    diff = np.abs(np.asarray(b.rgb(b.OUT / again["path"])).astype(int) - np.asarray(b.rgb(b.OUT / old["path"])))
    summary["reload_repro_max_abs_diff"] = int(diff.max())
    b.say(f"smoke reload repro max abs diff {diff.max()} mean {diff.mean():.3f}")
    if diff.mean() > 3:
        raise RuntimeError("reloaded session does not reproduce the first pass")

    # extended probe: absolute multiples of style_size on both anchors, same cases, same rule
    probe_cases = [c for c in cases["locked12"] if c["style"] in b.PROBE]
    matched = round(b.LYRA_NORM / space.style_size, 2)
    settings = {f"{a}_s{s:g}_l{int(l)}": (a, s, l) for a in ("mean", "zero") for s in (*b.HIGH, matched)
                for l in (0.0, 1.0) if not (a == "zero" and s == matched)}
    table = dict(summary["probe"]["chameleon"])
    first_table = sorted(table)
    for key, (anchor, strength, loosen) in settings.items():
        candidate = ks.replace(space, anchor=anchor, strength=1.0)
        rows = [draw(f"probe_cham/{key}", c["name"], c["name"], c["seed"],
                     ks.block_from_coords(candidate, ks.picture_coords(candidate, ref_x[c["style"]]), strength, loosen),
                     True, locked(c)) for c in probe_cases]
        table[key] = b.means(judged(rows))
        b.say(f"probe cham {key} csd {table[key]['csd']:.3f} dino {table[key]['dino']:.3f} "
              f"clip {table[key]['clip_t']:.3f}")
    winner, rule = b.pick(table)
    known = {f"{a}_s{s:g}_l{int(l)}": (a, s, l) for a in ("mean", "zero") for s in (1.0, 1.5, 2.0) for l in (0.0, 1.0)}
    known |= {f"zero_lyranorm{matched:g}_l{int(l)}": ("zero", matched, l) for l in (0.0, 1.0)} | settings
    anchor, strength, loosen = known[winner]
    changed = (anchor, strength, loosen) != (first["anchor"], first["strength"], first["loosen"])
    space = ks.replace(space, anchor=anchor, strength=strength, loosen=loosen)
    ks.save_space(space, b.OUT / "space")
    summary["first_pass"] = dict(
        setting=first, winner=summary["probe"]["winner"], probe_settings=first_table,
        bench_a={k: summary["bench_a"][k] for k in ("chameleon", "raw108")},
        bench_b={"chameleon": summary["bench_b"]["chameleon"]},
        bench_c={"chameleon": summary["bench_c"]["chameleon"]})
    summary["probe"] |= dict(chameleon=table, winner=winner, rule=rule,
                             setting=dict(anchor=anchor, strength=strength, loosen=loosen))
    b.write(b.OUT / "summary.json", summary)
    b.say(f"probe final winner {winner} ({rule}); changed {changed}")

    def retire(arm):
        """Keep the first pass renders and records under pass1/."""
        target = b.OUT / "renders/pass1" / arm
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(b.OUT / "renders" / arm, target)
        for key in [k for k in records if k.startswith(f"{arm}/")]:
            row = records.pop(key)
            records[f"pass1/{key}"] = row | dict(path=f"renders/pass1/{arm}/{row['name']}.png")

    redo = (["a_chameleon", "b_chameleon", "c_chameleon"] if changed else []) + \
           (["a_raw108"] if loosen != first["loosen"] else []) + ["c_blend_chameleon", "c_dial"]
    for arm in redo:
        retire(arm)

    def bench_a(arm, make):
        scored = judged([draw(f"a_{arm}", c["name"], c["name"], c["seed"], make(c), True, locked(c))
                         for c in cases["locked12"]])
        rest = [r for r in scored if r["style"] not in b.PROBE]
        summary["bench_a"][arm] = dict(
            all12=b.means(scored), non_probe8=b.means(rest),
            per_style={r["style"]: {k: r[k] for k in ("csd", "dino", "clip_t", "latency_s")} for r in scored})
        b.say(f"eval bench_a {arm} {summary['bench_a'][arm]['all12']}")
        b.write(b.OUT / "summary.json", summary)

    if "a_raw108" in redo:
        bench_a("raw108", lambda c: ks.StyleBlock(ref_x[c["style"]].reshape(ks.TOKENS, ks.DIM), loosen))
    if changed:
        bench_a("chameleon", lambda c: chameleon(c["style"], 1.0, loosen))
        rows = []
        for code in b.CODES:
            style = ks.sref_from_code(space, code)
            rows += [draw("b_chameleon", f"{code}__{key}", key, seed, style, True,
                          dict(caption=prompt, prompt=key, code=code)) for key, (prompt, seed) in b.PROMPTS.items()]
        scored = judged(rows)
        result = b.pairwise(judges, scored)
        result["csd_to_own_nostyle"] = b.to_nostyle(
            judges, scored, {k: b.OUT / f"renders/b_lora_only/{k}.png" for k in b.PROMPTS})
        summary["bench_b"]["chameleon"] = result
        b.say(f"eval bench_b chameleon {({k: v for k, v in result.items() if k != 'per_code'})}")
        rows = [draw("c_chameleon", c["name"], c["name"], c["seed"], chameleon(c["style"], 1.0, loosen), True,
                     locked(c)) for c in cases["showcase"]]
        summary["bench_c"]["chameleon"] = b.means(judged(rows))
        b.write(b.OUT / "summary.json", summary)

    shows = {c["name"]: c for c in cases["showcase"]}
    u10, s02 = b.SHOW[0], b.SHOW[2]
    bench, desk = shows[f"{u10}__astronaut_bench"], shows[f"{u10}__botanist_desk"]
    z_a, z_b = ks.picture_coords(space, ref_x[u10]), ks.picture_coords(space, ref_x[s02])
    blend = [draw("c_blend_chameleon", f"t{round(t * 100):03d}", bench["name"], bench["seed"],
                  ks.sref_blend(space, [(z_a, 1 - t), (z_b, t)]), True, dict(caption=bench["caption"], t=t))
             for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    dial = [draw("c_dial", f"sw{round(sw * 100):03d}", desk["name"], desk["seed"],
                 ks.block_from_coords(space, z_a, sw), True, dict(caption=desk["caption"], sw=sw))
            for sw in (0.0, 0.5, 1.0, 1.5, 2.0)]
    ends = [refs[u10], refs[s02]]
    blend, dial = b.strip(judges, blend, ends), b.strip(judges, dial, ends)
    keep(blend + dial)
    lyra_rows = [r for r in summary["bench_c"]["blend"] if r["arm"] == "c_blend_lyra"]
    summary["bench_c"] |= dict(blend=blend + lyra_rows, dial=dial)
    b.write(b.OUT / "summary.json", summary)
    b.say("eval bench_c done")

    # a fresh cli process must reproduce the bench b render of code 42
    del pipe, dit, judges
    gc.collect()
    torch.cuda.empty_cache()
    prompt, seed = b.PROMPTS["fox"]
    target = b.OUT / "cli_smoke_sref42.png"
    done = b.subprocess.run(
        [b.sys.executable, "-m", "chameleon.krea2_sref", "--space", str(b.OUT / "space"), "--sref", "42",
         "--prompt", prompt, "--seed", str(seed), "--out", str(target), "--turbo", turbo, "--lora", lora,
         "--processor", processor], capture_output=True, text=True, timeout=600)
    if done.returncode == 0:
        key = "b_chameleon/42__fox"
        diff = np.abs(np.asarray(b.rgb(target)).astype(int) - np.asarray(b.rgb(b.OUT / records[key]["path"])))
        summary["cli_smoke"] = dict(ok=True, max_abs_diff=int(diff.max()), mean_abs_diff=float(diff.mean()))
    else:
        summary["cli_smoke"] = dict(ok=False, error=done.stderr[-1500:])
    b.say(f"eval cli smoke {summary['cli_smoke']}")
    summary["extension_wall_s"] = b.time() - b.START
    b.write(b.OUT / "summary.json", summary)
    b.write(b.OUT / "records.json", records)
    packed = {str(p) for p in (b.OUT / "renders").rglob("*.png") if "pass1" not in p.parts
              and p.parent.name not in redo and "probe_cham" not in p.parts}
    packed |= {str(p) for p in (b.OUT / "renders/probe_cham").rglob("*.png") if p.parent.name not in settings}
    shutil.copy(b.OUT / "space" / ks.SPACE_FILE, b.OUT / ks.SPACE_FILE)  # only the calibration changed
    b.bundle("extension", packed)
    b.say("done all")


if __name__ == "__main__":
    main()
