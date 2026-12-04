"""CPU check: the linear patch embedding equals Qwen3-VL's stride == kernel Conv3d (needs torch)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "torch not installed")
class TestFastPatchEmbed(unittest.TestCase):
    def test_linear_matches_conv(self) -> None:
        from chameleon import krea2_sref as ks

        class Embed(torch.nn.Module):
            """The stock forward: view as [n, c, t, p, p], project, flatten to [n, d]."""

            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Conv3d(3, 64, kernel_size=(2, 16, 16), stride=(2, 16, 16), bias=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x.view(-1, 3, 2, 16, 16).to(self.proj.weight.dtype)).view(-1, 64)

        torch.manual_seed(0)
        embed = Embed().double()
        x = torch.randn(10, 3 * 2 * 16 * 16, dtype=torch.float64)
        before = embed(x)
        encoder = SimpleNamespace(visual=SimpleNamespace(patch_embed=embed))
        ks.fast_patch_embed(encoder)
        self.assertIsInstance(embed.proj, torch.nn.Linear)
        torch.testing.assert_close(embed(x), before, rtol=1e-10, atol=1e-10)
        ks.fast_patch_embed(encoder)  # idempotent
        torch.testing.assert_close(embed(x), before, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
