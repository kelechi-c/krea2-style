"""patch-embed check on 2 real images: stock bf16 Conv3d vs fused linear (A) vs separate-bias linear (B)."""
import json, sys
sys.path.insert(0, "/content/q/scripts"); sys.path.insert(0, "/content/q/src"); sys.path.insert(0, "/content/q/runs/krea2_textenc/upstream")
import numpy as np, torch
from PIL import Image
from torch.nn import functional as F
import runpod_krea2_neuron_audit as a
from chameleon import krea2_sref as ks
import colab_krea2_sref_build as b

rows = a.crossed_rows(); data = b.snapshot(b.DATA, b.DATA_REV, "datasets")
pics = [Image.open(data / rows[i]["file_name"]).convert("RGB").resize(ks.PICTURE_SIZE, Image.Resampling.LANCZOS) for i in (0, 500)]
px = [torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1) for im in pics]
pipe, _ = a.load_models()
enc = pipe.text_encoder
conv = enc.visual.patch_embed.proj
assert isinstance(conv, torch.nn.Conv3d), "encoder already patched"
inp = pipe.vl_processor(text=[ks.PICTURE] * 2, images=px, return_tensors="pt", do_rescale=False)
x = inp["pixel_values"].to("cuda", torch.bfloat16)
cin = conv.in_channels
view = x.view(-1, cin, *conv.kernel_size)
with torch.inference_mode():
    ref = conv(view).flatten(1)
    w = conv.weight.reshape(conv.out_channels, -1); bias = conv.bias
    out = dict(patches=int(x.shape[0]), dtype=str(ref.dtype), has_bias=bias is not None)
    for name, y in (("A_fused", F.linear(x, w, bias)), ("B_separate_bias", F.linear(x, w) + bias)):
        d = (y.float() - ref.float()).abs()
        out[name] = dict(exact_match_fraction=float((y == ref).float().mean()), max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()))
print("PATCH", json.dumps(out), flush=True)
json.dump(out, open("/content/out/patchcheck.json", "w"), indent=1)
