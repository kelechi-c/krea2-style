"""parity gate v4: new batched read vs stock single, against stock's own batch-size floor (stock batch 8 vs stock batch 1)."""
import json, sys, time
sys.path.insert(0, "/content/q/scripts"); sys.path.insert(0, "/content/q/src"); sys.path.insert(0, "/content/q/runs/krea2_textenc/upstream")
import numpy as np, torch
from PIL import Image
import runpod_krea2_neuron_audit as a
from chameleon import krea2_sref as ks
import colab_krea2_sref_build as b

GATE = dict(rule="pass if mean_i(new vs stock1) >= mean_i(floor_i) - .001 and min_i(new vs stock1) >= min_i(floor_i) - .003; floor_i = cosine(stock batch 8, stock batch 1) of style tokens",
            mean_margin=0.001, min_margin=0.003)
json.dump(dict(gate=GATE, written_before_evaluation=True), open("/content/out/parity4_gate.json", "w"), indent=1)

rows = a.crossed_rows()
data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
picks = [rows[i] for i in np.linspace(0, len(rows) - 1, 8).astype(int)]
pics = [Image.open(data / r["file_name"]).convert("RGB").resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS) for r in picks]
px = [torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1) for im in pics]
pipe, dit = a.load_models()
enc = pipe.text_encoder


def stock(idx):
    inp = pipe.vl_processor(text=[ks.PICTURE] * len(idx), images=[px[i] for i in idx], return_tensors="pt", do_rescale=False)
    inp = {k: v.to(enc.device, enc.dtype) if v.is_floating_point() else v.to(enc.device) for k, v in inp.items()}
    h = enc(**inp, output_hidden_states=True).hidden_states
    return torch.stack([h[i] for i in ks.LAYERS], dim=2)[:, ks.PREFIX:]


cos = torch.nn.functional.cosine_similarity
with torch.inference_mode():
    s1 = torch.cat([stock([i]) for i in range(8)])
    s8 = stock(list(range(8)))
    inp = pipe.vl_processor(text=[ks.PICTURE] * 8, images=px, return_tensors="pt", do_rescale=False)
    new = ks.picture_states_batch(pipe, inp)
    big = [px[i % 8] for i in range(32)]
    binp = pipe.vl_processor(text=[ks.PICTURE] * 32, images=big, return_tensors="pt", do_rescale=False)
    rates = []
    for _ in range(4):
        torch.cuda.synchronize(); t0 = time.time()
        ks.picture_states_batch(pipe, binp)
        torch.cuda.synchronize(); rates.append(32 / (time.time() - t0))
    t = {n: ks.style_tokens(dit, x).flatten(1) for n, x in (("s1", s1), ("s8", s8), ("new", new))}
    fl = lambda x: x.float().flatten(1)
    tok_new, tok_floor = cos(t["new"], t["s1"], dim=1).cpu().tolist(), cos(t["s8"], t["s1"], dim=1).cpu().tolist()
    raw_new, raw_floor = cos(fl(new), fl(s1), dim=1).cpu().tolist(), cos(fl(s8), fl(s1), dim=1).cpu().tolist()
    diag = {}
    for i in range(8):
        if min(raw_new[i], raw_floor[i]) < 0.9:
            for name, other in (("new", new), ("stock_b8", s8)):
                d = (other[i].float() - s1[i].float()).abs()
                f = int(d.argmax()); tok, rest = divmod(f, 12 * 2560); tap, ch = divmod(rest, 2560)
                diag[f"image{i}_{name}_vs_stock1"] = dict(token=tok, tap_position=tap, layer=ks.LAYERS[tap], channel=ch,
                    abs_diff=float(d.flatten()[f]), value_other=float(other[i].float().flatten()[f]), value_stock1=float(s1[i].float().flatten()[f]),
                    stock1_max_abs=float(s1[i].float().abs().max()))
mean_new, mean_floor = float(np.mean(tok_new)), float(np.mean(tok_floor))
min_new, min_floor = min(tok_new), min(tok_floor)
passed = mean_new >= mean_floor - GATE["mean_margin"] and min_new >= min_floor - GATE["min_margin"]
out = dict(gate=GATE, images=[r["image_id"] for r in picks], new_vs_stock1_token_cos=tok_new, floor_token_cos=tok_floor,
           new_vs_stock1_raw_cos=raw_new, floor_raw_cos=raw_floor, mean_new=mean_new, mean_floor=mean_floor, min_new=min_new,
           min_floor=min_floor, passed=bool(passed), sink_diagnosis=diag, img_per_s_batch32_warm=rates[1:], layers=list(ks.LAYERS))
print("PARITY4", json.dumps(out), flush=True)
json.dump(out, open("/content/out/parity4.json", "w"), indent=1)
