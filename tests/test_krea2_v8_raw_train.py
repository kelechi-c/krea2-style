"""cpu checks for the krea-2 v8 raw trainer: v5 data parity (pairs, buckets, sampled shares, augmentation), grid order,
times, schedule, step budget, and a full dry run of the job on a tiny vendored krea dit with fake encoders and hub.

the dry run needs torch, diffusers and a transformers with qwen3-vl (for the vendored pipeline's import)."""
import collections
import dataclasses as dc
import json
import pathlib as pl
import random
import sys
import time
import types

import pytest
import torch
from PIL import Image

ROOT = pl.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "runs/krea2_textenc/upstream")]

import krea2_turbo_lora_v5 as v5  # noqa: E402
import krea2_v8_raw_train as v8  # noqa: E402

try:
    import qwen_v5_train as q5  # noqa: E402 - the parity reference; only in the chameleon tree
except ImportError:
    q5 = None

MANIFEST = ROOT / "runs/qwen_v5/dataset/manifest.json"
GATES = ROOT / "runs/qwen_v5/gates.json"
V5_CONFIG = ROOT / "runs/qwen_v5/config.json"
needs_v5 = pytest.mark.skipif(q5 is None or not (MANIFEST.exists() and GATES.exists()), reason="needs the qwen v5 code and manifest")


def real() -> tuple[list[dict], dict[str, dict]]:
    return v8.gated(json.loads(MANIFEST.read_text()), json.loads(GATES.read_text()), v8.MANIFEST_SHA)


@needs_v5
def test_gated_set_matches_the_v5_run() -> None:
    pairs, images = real()
    comp = v8.composition(pairs, images, v8.Config())
    ref = json.loads(V5_CONFIG.read_text())["composition"]
    for key in ("pairs", "units", "by_source", "sampled_share_by_source", "buckets"):
        assert comp[key] == ref[key], key
    assert all(v8.target_size(i, (768, 640, 512)) == q5.target_size(i, (768, 640, 512)) for i in images.values())
    with pytest.raises(RuntimeError):
        v8.gated(json.loads(MANIFEST.read_text()), json.loads(GATES.read_text()), "0" * 64)


@needs_v5
def test_augment_matches_v5() -> None:
    im = Image.effect_noise((300, 420), 80).convert("RGB")
    for seed in range(6):
        a = v8.augment_ref(im, random.Random(seed), 128, (0.85, 1.0))
        b = q5.augment_ref(im, random.Random(seed), 128, (0.85, 1.0))
        assert a.tobytes() == b.tobytes()


def test_grid_is_rows_then_cols() -> None:
    assert v8.grid((640, 960)) == (60, 40)  # (width, height) -> (rows, cols)
    assert v8.grid((352, 512)) == (32, 22)
    assert v8.grid((640, 960)) == v5.grid_of(960, 640)  # v7 convention: grid_of(height, width)


def test_times() -> None:
    cfg = v8.Config()
    assert v5.calculate_shift(48 * 48) == pytest.approx(0.7167, abs=1e-4)
    row = v8.t_stats(collections.Counter({(768, 768): 3}), cfg)["768x768"]
    plain = v8.t_stats(collections.Counter({(768, 768): 3}), dc.replace(cfg, logit_mean=0.0))["768x768"]
    assert row["mu"] == 0.717 and row["pairs"] == 3
    assert all(a > b for a, b in zip(row["deciles"], plain["deciles"]))
    # median: sigmoid(0.15) shifted by mu
    assert row["deciles"][4] == pytest.approx(v5.shift_time(torch.tensor(0.15).sigmoid(), 0.7167).item(), abs=0.005)


@needs_v5
def test_schedule() -> None:
    pairs, _ = real()
    cfg = v8.Config()
    steps = v8.schedule(pairs, cfg)
    flat = [s for st in steps for s in st]
    assert len(steps) == 800 and all(len(s) == 8 for s in steps) and [s.slot for s in steps[3]] == list(range(8))
    modes = collections.Counter(s.mode for s in flat)
    assert modes[v8.NOREF] == 960 and modes[v8.EMPTY] == 640
    share = collections.Counter(pairs[s.pair]["source"] for s in flat)
    assert share["mj"] / len(flat) == pytest.approx(0.0565, abs=0.006)
    assert share["moodboard"] / len(flat) == pytest.approx(0.1855, abs=0.008)
    prefix = collections.Counter(s.mode for st in steps[:600] for s in st)
    assert prefix[v8.NOREF] / 4800 == pytest.approx(0.15, abs=0.01)


def test_step_budget_and_lr() -> None:
    cfg = v8.Config()
    assert v8.plan_steps(10, 2.0, 3000, cfg) == 800
    assert v8.plan_steps(10, 3.0, 2000, cfg) == 600  # 606 fit after the 90 s reserve and 5% margin
    assert v8.plan_steps(10, 5.0, 500, cfg) == 300  # floor; the deadline stops the loop earlier if needed
    assert v8.lr_at(40, 600, cfg) == pytest.approx(1e-4)
    assert v8.lr_at(600, 600, cfg) == pytest.approx(1e-5)
    assert v8.lr_at(5, 800, cfg) == v8.lr_at(5, 600, cfg)


def test_dry_run(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ostris = pytest.importorskip("ostris_krea2_edit_pipeline")
    torch.manual_seed(0)
    net = ostris.Krea2Transformer2DModel(
        num_layers=2, attention_head_dim=16, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        timestep_embed_dim=16, text_hidden_dim=2560, text_num_attention_heads=20, text_num_key_value_heads=20,
        text_intermediate_size=40, num_layerwise_text_blocks=1, num_refiner_text_blocks=1, axes_dims_rope=(4, 6, 6))
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.02)
    net.to(torch.bfloat16).eval().requires_grad_(False)
    pipe_cls = ostris.Krea2OstrisEditPipeline
    pipe = types.SimpleNamespace(prepare_position_ids=pipe_cls.prepare_position_ids)

    def setup(cfg: v8.Config) -> v5.Env:
        lora = v5.attach(net, cfg, device="cpu", expect=None)
        ids = torch.zeros(4, 4, 3)
        ids[..., 0], ids[..., 1], ids[..., 2] = 1, torch.arange(4)[:, None], torch.arange(4)[None]
        return v5.Env(pipe, net, net, lora, {64: ids.reshape(-1, 3)})

    hub: dict[str, bytes] = {}
    seen: list[list[str]] = []

    def commit(api, repo, repo_type, files, message, strict=True) -> None:
        assert repo == v8.OUT_REPO and repo_type == "dataset" and all(k.startswith("krea2_v8_raw/") for k in files)
        hub.update({k: pl.Path(p).read_bytes() for k, p in files.items()})
        seen.append(sorted(files))

    pairs = [dict(ref=f"i{k}", target=f"i{(k + 1) % 4}", source=("mj", "k1")[k % 2], style="s") for k in range(4)]
    images = {f"i{k}": dict(id=f"i{k}", source=("mj", "k1")[k % 2], part="b", width=(64, 96)[k % 2], height=(96, 64)[k % 2])
              for k in range(4)}
    torch.manual_seed(1)
    taps_calls: list[tuple[int, bool]] = []

    def encode_taps(p, prompts, views=None):
        taps_calls.append((len(prompts), views is not None))
        return [torch.randn(5 + len(t) % 3, 12, 2560, dtype=torch.bfloat16) for t in prompts]

    monkeypatch.setattr(v8, "DEV", "cpu")
    monkeypatch.setattr(v8, "load_dataset", lambda: (pairs, images, {f"i{k}": "a cat" for k in range(4)}))
    monkeypatch.setattr(v8, "fetch", lambda im: {i: Image.new("RGB", (d["width"], d["height"]), "red") for i, d in im.items()})
    monkeypatch.setattr(v5, "setup", setup)
    monkeypatch.setattr(v5, "hub_api", lambda: None)
    monkeypatch.setattr(v5, "commit", commit)
    monkeypatch.setattr(v5, "tune_backends", lambda: None)
    monkeypatch.setattr(v5, "fetch_models", lambda dit, repo=None: tmp_path)
    monkeypatch.setattr(v5, "dit_root", lambda turbo, repo: tmp_path)
    monkeypatch.setattr(v5, "processor_dir", lambda: "")
    monkeypatch.setattr(v5, "versions", lambda: {})
    monkeypatch.setattr(v5, "vl_view", lambda p, im: im)
    monkeypatch.setattr(v5, "encode_taps", encode_taps)
    monkeypatch.setattr(v5, "encode_latents", lambda p, ims: [
        torch.randn(im.height // 16 * (im.width // 16), 64, dtype=torch.bfloat16) for im in ims])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "cpu")
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(
        init=lambda **kw: types.SimpleNamespace(url="http://w", dir="", log=lambda row: None, summary={}, finish=lambda: None),
        Settings=lambda **kw: None, Histogram=lambda **kw: None))
    base = v8.Config
    monkeypatch.setattr(v8, "Config", lambda: base(steps=9, min_steps=4, round_to=1, measure_at=4, save_every=3, warmup=2,
                                                   ref_px=64, ref_sizes=(64,), rank=4, alpha=4, eff_batch=4,
                                                   ref_dropout=0.25, tiers=(64,), final_reserve_s=0.0))
    v8.run(v8.parse_args(["--work", str(tmp_path), "--created", str(time.time())]))
    config = json.loads(hub["krea2_v8_raw/config.json"])
    done = json.loads(hub["krea2_v8_raw/training.json"])
    assert config["total_steps"] == 9 and done["steps"] == 9 and config["wandb"] == "http://w"
    assert {"krea2_v8_raw/ckpt/step_0003.safetensors", "krea2_v8_raw/ckpt/step_0006.safetensors",
            "krea2_v8_raw/ckpt/step_0009.safetensors", "krea2_v8_raw/krea2_raw_lora_v8.safetensors",
            "krea2_v8_raw/train_history.json"} <= set(hub)
    assert len(json.loads(hub["krea2_v8_raw/train_history.json"])) == 9
    assert done["ref_dropped_samples"] == 9 and any(not v for _, v in taps_calls)
    assert config["preflight"]["zero_lora_relative_gap"] <= 1e-5
    from safetensors.torch import load

    weights = load(hub["krea2_v8_raw/krea2_raw_lora_v8.safetensors"])
    assert len(weights) == 2 * config["lora_modules"] and any(w.float().abs().sum() > 0 for k, w in weights.items() if "lora_B" in k)
    # an already passed deadline still ends with a pushed final checkpoint
    hub.clear()
    v8.run(v8.parse_args(["--work", str(tmp_path / "late"), "--created", str(time.time() - 3600)]))
    assert json.loads(hub["krea2_v8_raw/training.json"])["steps"] == 1 and "krea2_v8_raw/krea2_raw_lora_v8.safetensors" in hub


def test_eval_prompts_match_the_v5_showcase() -> None:
    show = pytest.importorskip("qwen_v5_showcase")
    modal_eval = pytest.importorskip("modal_krea2_v8_eval")
    assert modal_eval.PROMPTS == show.PROMPTS
