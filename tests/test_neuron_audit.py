"""CPU checks of the neuron-audit maths on planted neurons (numpy; the torch-device nulls when torch is installed)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon import neuron_audit as na  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

STYLES, SUBJECTS = 12, 20


def planted(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fully crossed design; neurons 0-4 style only, 5-9 subject only, 10-14 both, 15-59 noise."""
    rng = np.random.default_rng(seed)
    style = np.repeat(np.arange(STYLES), SUBJECTS).astype(str)
    subject = np.tile(np.arange(SUBJECTS), STYLES).astype(str)
    s, c = rng.standard_normal((STYLES, 60)), rng.standard_normal((SUBJECTS, 60))
    si, ci = na.codes(style)[0], na.codes(subject)[0]
    w_s = np.r_[np.full(5, 3.0), np.zeros(5), np.full(5, 3.0), np.zeros(45)]
    w_c = np.r_[np.zeros(5), np.full(5, 3.0), np.full(5, 3.0), np.zeros(45)]
    y = s[si] * w_s + c[ci] * w_c + rng.standard_normal((len(si), 60))
    return y.astype(np.float32), style, subject


class TestAudit(unittest.TestCase):
    def test_two_way_recovers_planted_factors(self) -> None:
        y, style, subject = planted()
        es, ec = na.two_way(y, style, subject)
        self.assertGreater(es[:5].min(), 0.5)
        self.assertLess(ec[:5].max(), 0.2)
        self.assertGreater(ec[5:10].min(), 0.5)
        self.assertLess(es[5:10].max(), 0.2)
        self.assertGreater(min(es[10:15].min(), ec[10:15].min()), 0.1)

    def test_noise_sits_at_chance(self) -> None:
        rng = np.random.default_rng(3)
        y = rng.standard_normal((STYLES * SUBJECTS, 400)).astype(np.float32)
        style = np.repeat(np.arange(STYLES), SUBJECTS).astype(str)
        subject = np.tile(np.arange(SUBJECTS), STYLES).astype(str)
        es, ec = na.two_way(y, style, subject)
        n = STYLES * SUBJECTS
        self.assertAlmostEqual(float(es.mean()), (STYLES - 1) / (n - 1), delta=0.01)
        self.assertAlmostEqual(float(ec.mean()), (SUBJECTS - 1) / (n - 1), delta=0.01)

    def test_one_way_matches_two_way_with_one_subject(self) -> None:
        y, style, _ = planted()
        one = na.one_way(y, style)
        es, _ = na.two_way(y, style, np.zeros(len(style)).astype(str))
        np.testing.assert_allclose(one, es, atol=1e-5)

    def test_null_and_classification(self) -> None:
        y, style, subject = planted()
        out = na.two_way_null({"a": y}, style, subject, permutations=100, seed=1)["a"]
        self.assertLess(float(out["style"].threshold), 0.3)
        dens = np.ones(60)
        v = na.classify(dens, out["style"].observed, out["subject"].observed, out["style"].p_adj,
                        out["subject"].p_adj)
        self.assertTrue(v.style_clean[:5].all() and not v.style_clean[5:10].any() and not v.style_clean[15:].any())
        self.assertTrue(v.content_clean[5:10].all() and not v.content_clean[:5].any() and not v.content_clean[15:].any())
        self.assertTrue(v.mixed[15:].all())
        self.assertFalse((v.dead | v.style_clean | v.content_clean | v.mixed).sum() != 60)
        dead = na.classify(np.zeros(60), out["style"].observed, out["subject"].observed, out["style"].p_adj,
                           out["subject"].p_adj)
        self.assertTrue(dead.dead.all())

    def test_density_and_rotation_commute_with_the_mean(self) -> None:
        rng = np.random.default_rng(0)
        peak, floor = rng.random((50, 8)), -rng.random((50, 8)) * 0.01
        self.assertTrue(((na.density(peak, floor) > 0) & (na.density(peak, floor) <= 1)).all())
        tokens = rng.standard_normal((20, 96, 16)).astype(np.float32)
        rot = na.random_directions(16, 16, seed=2)
        np.testing.assert_allclose((tokens @ rot).mean(1), tokens.mean(1) @ rot, atol=1e-5)

    def test_permute_within_keeps_strata(self) -> None:
        strata = np.repeat(np.arange(5), 6)
        values = np.arange(30)
        out = na.permute_within(strata, values, np.random.default_rng(0))
        for s in range(5):
            self.assertEqual(sorted(out[strata == s]), sorted(values[strata == s]))

    def test_tail_stats_gaussian_kurtosis_near_zero(self) -> None:
        t = na.tail_stats(np.random.default_rng(0).standard_normal(200000))
        self.assertAlmostEqual(t["excess_kurtosis"], 0, delta=0.1)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_torch_nulls_match_numpy(self) -> None:
        y, style, subject = planted(1)
        layers = {"a": y, "b": y[:, ::-1].copy() * 2}
        two = [na.two_way_null(layers, style, subject, 25, seed=4, device=d) for d in (None, "cpu")]
        for n in layers:
            for f in ("style", "subject"):
                a, b = two[0][n][f], two[1][n][f]
                np.testing.assert_allclose(a.null_max, b.null_max, rtol=1e-4)
                self.assertAlmostEqual(a.null_mean, b.null_mean, places=5)
                np.testing.assert_array_equal(a.exceed, b.exceed)
        labels = np.repeat(np.arange(15), 9).astype(str)
        noise = {"a": np.random.default_rng(5).standard_normal((135, 40)).astype(np.float32)}
        one = [na.one_way_null(noise, labels, 30, seed=2, device=d) for d in (None, "cpu")]
        np.testing.assert_allclose(one[0]["a"].null_max, one[1]["a"].null_max, rtol=1e-4)
        self.assertAlmostEqual(one[0]["a"].null_mean, one[1]["a"].null_mean, places=5)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_rotate_matches_numpy(self) -> None:
        rng = np.random.default_rng(6)
        y, r = rng.standard_normal((50, 30)).astype(np.float32), na.random_directions(30, 30, seed=1)
        np.testing.assert_allclose(na.rotate(y, r, "cpu"), na.rotate(y, r), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
