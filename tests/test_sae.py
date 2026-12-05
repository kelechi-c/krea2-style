"""CPU checks of the top-k sae and its edit helpers."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon import sae as S  # noqa: E402


class TestSae(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.sae = S.TopKSae(32, 128, 4)
        self.x = torch.randn(256, 32) * 3 + 1.0
        S.fit_input_stats(self.sae, self.x)

    def test_sparsity_and_unit_decoder(self) -> None:
        z = self.sae.encode(self.x)
        self.assertTrue(((z > 0).sum(-1) <= 4).all())
        self.assertTrue(torch.allclose(self.sae.dec.norm(dim=1), torch.ones(128), atol=1e-5))
        self.assertAlmostEqual(float(self.sae.normalise(self.x).norm(dim=1).mean()), 1.0, places=4)

    def test_noop_edit_is_identity(self) -> None:
        mean = self.x.mean(0)
        y = S.edit_tokens(self.sae, self.x, mean)
        torch.testing.assert_close(y, self.x)

    def test_edit_changes_only_chosen_latents(self) -> None:
        mean = self.x.mean(0)
        z = self.sae.encode(self.x + mean)
        j = int(z.sum(0).argmax())
        y = S.edit_tokens(self.sae, self.x, mean, zero_idx=torch.tensor([j]))
        expected = self.x - (z[:, j:j + 1] * self.sae.dec[j]) / self.sae.scale
        torch.testing.assert_close(y, expected, atol=1e-4, rtol=1e-4)
        y2 = S.edit_tokens(self.sae, self.x, mean, scale_idx=torch.tensor([j]), scale=1.5)
        torch.testing.assert_close(y2, self.x + 0.5 * (z[:, j:j + 1] * self.sae.dec[j]) / self.sae.scale,
                                   atol=1e-4, rtol=1e-4)

    def test_training_lowers_fvu(self) -> None:
        sae = S.TopKSae(32, 128, 8)
        S.fit_input_stats(sae, self.x)
        xn = sae.normalise(self.x)
        opt = torch.optim.Adam(sae.parameters(), lr=2e-3)
        dead = torch.zeros(128, dtype=torch.bool)
        first = float(S.step_loss(sae, xn, dead).fvu)
        for _ in range(150):
            loss = S.step_loss(sae, xn, dead)
            opt.zero_grad()
            loss.total.backward()
            opt.step()
            sae.norm_dec()
        self.assertLess(float(S.step_loss(sae, xn, dead).fvu), first)


if __name__ == "__main__":
    unittest.main()
