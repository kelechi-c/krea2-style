"""Evaluation embedders (never used as a training loss): style = oneig-styleencoder and csd, content = clip-t
(openai clip vit-l/14), leakage = dinov2-base cls similarity to the reference. all return l2-normalised fp32 rows.
"""

import argparse
import typing as tp

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLIP_MEAN: tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)


def _prep(ims: list[Image.Image], size: int, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    """Short side -> size (bicubic), centre crop, normalise."""
    out = []
    for im in ims:
        im = im.convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.Resampling.BICUBIC)
        w, h = im.size
        x0, y0 = (w - size) // 2, (h - size) // 2
        a = np.asarray(im.crop((x0, y0, x0 + size, y0 + size)), dtype=np.float32) / 255
        out.append(((torch.from_numpy(a) - torch.tensor(mean)) / torch.tensor(std)).permute(2, 0, 1))
    return torch.stack(out)


def _tensor(x: tp.Any) -> torch.Tensor:
    """get_*_features may return a tensor or a model output depending on the transformers version."""
    return x if isinstance(x, torch.Tensor) else x.pooler_output


class Judges:
    """Lazy holder of the four embedders on one device."""

    def __init__(self, dev: str = "cuda") -> None:
        self.dev = dev
        self._m: dict[str, tp.Any] = {}

    def _get(self, name: str) -> tp.Any:
        if name not in self._m:
            self._m[name] = getattr(self, f"_load_{name}")()
        return self._m[name]

    def _load_oneig(self) -> tp.Any:
        from transformers import CLIPVisionModelWithProjection
        return CLIPVisionModelWithProjection.from_pretrained("xingpng/OneIG-StyleEncoder").to(self.dev).eval()

    def _load_csd(self) -> tp.Any:
        import open_clip
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("tomg-group-umd/CSD-ViT-L", "pytorch_model.bin")
        safe = [argparse.Namespace, np.dtype, (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                (np.core.multiarray.scalar, "numpy._core.multiarray.scalar")]
        safe += [type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32", "bool")]
        with torch.serialization.safe_globals(safe):
            sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = sd.get("model_state_dict", sd)
        sd = {k.removeprefix("module."): v for k, v in sd.items() if isinstance(v, torch.Tensor)}
        visual = open_clip.create_model("ViT-L-14", pretrained=None).visual
        visual.proj = None
        res = visual.load_state_dict({k.removeprefix("backbone."): v for k, v in sd.items()
                                      if k.startswith("backbone.") and k != "backbone.proj"}, strict=False)
        assert not res.missing_keys, res
        return visual.to(self.dev).eval(), sd["last_layer_style"].float().to(self.dev)

    def _load_clip(self) -> tp.Any:
        from transformers import CLIPModel, CLIPTokenizer
        return (CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(self.dev).eval(),
                CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14"))

    def _load_dino(self) -> tp.Any:
        from transformers import AutoModel
        return AutoModel.from_pretrained("facebook/dinov2-base").to(self.dev).eval()

    @torch.no_grad()
    def embed(self, name: tp.Literal["oneig", "csd", "clip", "dino", "dino_gram"], ims: list[Image.Image], bs: int = 32) -> torch.Tensor:
        """(n, d) normalised image embeddings."""
        out = []
        for i in range(0, len(ims), bs):
            chunk = ims[i:i + bs]
            if name == "oneig":
                e = self._get("oneig")(pixel_values=_prep(chunk, 224, CLIP_MEAN, CLIP_STD).to(self.dev)).image_embeds
            elif name == "csd":
                vis, w = self._get("csd")
                e = vis(_prep(chunk, 224, CLIP_MEAN, CLIP_STD).to(self.dev)) @ w
            elif name == "clip":
                e = _tensor(self._get("clip")[0].get_image_features(
                    pixel_values=_prep(chunk, 224, CLIP_MEAN, CLIP_STD).to(self.dev)))
            elif name == "dino_gram":
                patches = self._get("dino")(
                    pixel_values=_prep(chunk, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).to(self.dev)
                ).last_hidden_state[:, 1:].float()
                e = torch.cat([patches.mean(dim=1), patches.std(dim=1)], dim=-1)
            else:
                e = self._get("dino")(pixel_values=_prep(chunk, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                                      .to(self.dev)).last_hidden_state[:, 0]
            out.append(F.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def text(self, prompts: list[str]) -> torch.Tensor:
        """(n, 768) normalised clip text embeddings."""
        model, tok = self._get("clip")
        t = tok(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
        return F.normalize(_tensor(model.get_text_features(**t)).float(), dim=-1).cpu()
