"""same-gpu regression: the pre-gate sref_forward (copied from the file before the gate edit) vs the gated forward with no gate."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, "/content/q/src")
sys.path.insert(0, "/content/q/runs/krea2_textenc/upstream")
from chameleon import krea2_sref as ks

T = "/hf/hub/models--krea--Krea-2-Turbo/snapshots/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
P = "/hf/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"


def legacy(dit, state, hidden_states, encoder_hidden_states, timestep, position_ids, encoder_attention_mask=None,
           ref_seq_len=0, ref_kv_cache=None, attention_kwargs=None, return_dict=False):
    temb = dit.time_embed(timestep, dtype=hidden_states.dtype)
    modulation = dit.time_mod_proj(F.gelu(temb, approximate="tanh"))
    text = dit.txt_in(dit.text_fusion(encoder_hidden_states, attention_mask=None))
    words = text.shape[1] - ks.SUFFIX
    if state.tokens is not None:
        block = state.tokens.to(text.device, text.dtype)[None].expand(text.shape[0], -1, -1)
        text = torch.cat([text, block], dim=1)
        position_ids = torch.cat([position_ids.new_zeros(block.shape[1], 3), position_ids])
    hidden = torch.cat([text, dit.img_in(hidden_states)], dim=1)
    rotary = dit.rotary_emb(position_ids)
    mask = None
    if state.loosen and state.step < len(ks.LOOSEN_RAMP) and words > 0:
        mask = hidden.new_zeros(1, 1, 1, hidden.shape[1])
        mask[..., :words] = -state.loosen * ks.LOOSEN_RAMP[state.step]
    state.step += 1
    for layer in dit.transformer_blocks:
        hidden = layer(hidden, modulation, rotary, mask)
    return (dit.final_layer(hidden[:, text.shape[1]:], temb),)


space = ks.load_space(Path("/content/space"), "default")
pipe = ks.load_pipeline(T, "/content/inputs/adapters/krea2_style_reference.safetensors", P)
with torch.inference_mode():
    embeds, mask = pipe.encode_prompt("a red fox sitting on a snowy stone bridge", None, 1, 512, torch.device("cuda"))
for name, loosen in (("loosen0", 0.0), ("loosen1", 1.0)):
    style = ks.sref_from_code(space, 42, 1.0, loosen)
    new = np.asarray(ks.sample(pipe, embeds, mask, 4101, style)).astype(int)
    ks.sref_forward, saved = legacy, ks.sref_forward
    old = np.asarray(ks.sample(pipe, embeds, mask, 4101, style)).astype(int)
    ks.sref_forward = saved
    print(f"LEGACY_CHECK {name} max {np.abs(new - old).max()} mean {np.abs(new - old).mean():.4f}", flush=True)
