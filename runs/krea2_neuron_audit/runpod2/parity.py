"""parity gate: stock hf qwen3-vl read (one picture per call) vs ks.picture_states_batch, compared after text_fusion + txt_in."""
import json, sys, time
sys.path.insert(0, "/content/q/scripts"); sys.path.insert(0, "/content/q/src"); sys.path.insert(0, "/content/q/runs/krea2_textenc/upstream")
import numpy as np, torch
from PIL import Image
import runpod_krea2_neuron_audit as a
from chameleon import krea2_sref as ks
import colab_krea2_sref_build as b

rows = a.crossed_rows()
data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
picks = [rows[i] for i in np.linspace(0, len(rows) - 1, 8).astype(int)]
pics = [Image.open(data / r["file_name"]).convert("RGB") for r in picks]
pipe, dit = a.load_models()
enc = pipe.text_encoder
stock = []
t = time.time()
with torch.inference_mode():
    for im in pics:
        im = im.resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS)
        px = torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)
        inp = pipe.vl_processor(text=[ks.PICTURE], images=[px], return_tensors="pt", do_rescale=False)
        inp = {k: v.to(enc.device, enc.dtype) if v.is_floating_point() else v.to(enc.device) for k, v in inp.items()}
        h = enc(**inp, output_hidden_states=True).hidden_states
        stock.append(torch.stack([h[i] for i in ks.LAYERS], dim=2)[0, ks.PREFIX:])
    stock_s = time.time() - t
    stock = torch.stack(stock)
    t = time.time()
    inputs = a.vl_inputs(pipe, pics, __import__("concurrent.futures", fromlist=["x"]).ThreadPoolExecutor(4)) if False else None
    ims = [im.resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS) for im in pics]
    px = [torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1) for im in ims]
    inp = pipe.vl_processor(text=[ks.PICTURE] * 8, images=px, return_tensors="pt", do_rescale=False)
    new = ks.picture_states_batch(pipe, inp["pixel_values"], inp["image_grid_thw"], inp["input_ids"])
    torch.cuda.synchronize(); new_s = time.time() - t
    tok_stock = ks.style_tokens(dit, stock).flatten(1)
    tok_new = ks.style_tokens(dit, new).flatten(1)
    cos = torch.nn.functional.cosine_similarity(tok_stock, tok_new, dim=1).cpu().tolist()
    cos_states = torch.nn.functional.cosine_similarity(stock.float().flatten(1), new.float().flatten(1), dim=1).cpu().tolist()
out = dict(images=[r["image_id"] for r in picks], style_token_cosine=cos, states_cosine=cos_states, min_cosine=min(cos),
           threshold=0.999, passed=min(cos) >= 0.999, stock_s_per_img=stock_s / 8, batch_total_s=new_s)
print("PARITY", json.dumps(out), flush=True)
json.dump(out, open("/content/out/parity.json", "w"), indent=1)
