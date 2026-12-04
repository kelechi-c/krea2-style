"""CPU checks of the krea2 sref math on planted styles (no torch, no model)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon import krea2_sref as ks  # noqa: E402

TOKENS, DIM, K = 4, 600, 8


def planted(styles: int, images: int, seed: int, maps: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Style signal in one subspace, three times louder per-image content in another, plus noise."""
    rng = np.random.default_rng(seed)
    style, content = maps
    s = np.repeat(rng.standard_normal((styles, len(style))), images, axis=0)
    c = 3 * rng.standard_normal((styles * images, len(content)))
    x = s @ style + c @ content + 0.05 * rng.standard_normal((styles * images, TOKENS * DIM)) + 2.0
    return x.astype(np.float32), [f"{seed}_{i // images:03d}" for i in range(styles * images)]


class TestSref(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ks.TOKENS, ks.DIM, ks.COORDS = TOKENS, DIM, K
        rng = np.random.default_rng(0)
        maps = tuple(rng.standard_normal((n, TOKENS * DIM)) / np.sqrt(TOKENS * DIM) for n in (K, 12))
        cls.x, cls.labels = planted(60, 6, 1, maps)
        cls.held, cls.held_labels = planted(10, 6, 2, maps)
        cls.pca = ks.pca(cls.x)
        cls.fisher = ks.fisher(cls.pca, cls.labels, r=40, reg=0.1, k=K)
        cls.space = ks.build(cls.pca, cls.fisher, cls.labels)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return x @ self.space.encode.T - self.space.bias

    def test_dual(self) -> None:
        np.testing.assert_allclose(self.space.encode @ self.space.basis.T, np.eye(K), atol=5e-3)
        np.testing.assert_allclose(self.fisher.weights.T @ self.fisher.dual, np.eye(K), atol=1e-8)

    def test_encoder_matches_principal_coordinates(self) -> None:
        z = ks.principal(self.pca, self.fisher.r) @ self.fisher.weights
        np.testing.assert_allclose(self.encode(self.x), z, atol=1e-3 * np.abs(z).max())
        y = ks.project(self.pca, self.held, self.fisher.r) @ self.fisher.weights
        np.testing.assert_allclose(self.encode(self.held), y, atol=1e-3 * np.abs(y).max())

    def test_fisher_removes_content_on_held_out_styles(self) -> None:
        before = ks.within_between(self.held, self.held_labels)["between_over_within"]
        after = ks.within_between(self.encode(self.held), self.held_labels)["between_over_within"]
        self.assertGreater(after, 4 * before)

    def test_codes_blends_and_blocks(self) -> None:
        space = self.space
        np.testing.assert_array_equal(ks.sref_from_code(space, 7).tokens, ks.sref_from_code(space, 7).tokens)
        code, sim = ks.nearest_code(space, ks.code_coords(space, 123), search=500)
        self.assertEqual(code, 123)
        self.assertAlmostEqual(sim, 1.0, places=4)
        self.assertIsNone(ks.block_from_coords(space, ks.code_coords(space, 7), 0.0).tokens)
        ends = ks.blend_coords(space, [(7, 1.0), (9, 0.0)])
        np.testing.assert_allclose(ends, ks.code_coords(space, 7), rtol=1e-4)
        mid = ks.blend_coords(space, [(7, 0.5), (9, 0.5)])
        sizes = [ks.size_of(space, ks.code_coords(space, c)) for c in (7, 9)]
        self.assertAlmostEqual(ks.size_of(space, mid), sum(sizes) / 2, delta=1e-3 * sizes[0])
        read = ks.sref_from_tokens(space, self.x[0], search=0)
        self.assertAlmostEqual(ks.size_of(space, read.z), space.style_size, delta=1e-3 * space.style_size)

    def test_mean_anchor_dial_is_continuous(self) -> None:
        space = ks.replace(self.space, anchor="mean", strength=3.0)
        z = ks.code_coords(space, 3)
        offset = (z @ space.basis).reshape(TOKENS, DIM)
        for sw, share in ((0.5, 0.5), (1.0, 1.0), (2.0, 1.0)):
            want = sw * 3.0 * offset + share * space.mean.reshape(TOKENS, DIM)
            np.testing.assert_allclose(ks.block_from_coords(space, z, sw).tokens, want, rtol=1e-5, atol=1e-5)

    def test_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ks.save_space(ks.replace(self.space, anchor="mean", strength=1.5, loosen=1.0), Path(tmp))
            loaded = ks.load_space(Path(tmp))
        self.assertEqual((loaded.anchor, loaded.strength, loaded.loosen), ("mean", 1.5, 1.0))
        np.testing.assert_array_equal(loaded.basis, self.space.basis)
        np.testing.assert_allclose(loaded.encode, self.space.encode)

    def test_centroid_space_is_orthonormal_and_descending(self) -> None:
        space = ks.fit_centroid(self.x, self.labels)
        np.testing.assert_allclose(space.basis @ space.basis.T, np.eye(K), atol=2e-3)
        self.assertTrue((np.diff(space.sd) <= 0).all())
        self.assertAlmostEqual(space.style_size, float(np.sqrt((space.sd ** 2).sum())), places=4)
        means = ks.style_means(self.x, self.labels)
        np.testing.assert_allclose(means, ks.centroids(self.x, self.labels)[0], atol=1e-5)
        coords = (means - means.mean(0)) @ space.basis.T
        np.testing.assert_allclose(coords.std(0), space.sd, rtol=5e-3)

    def test_calibrated_code_norm_and_sw_dial(self) -> None:
        space = ks.calibrate(ks.fit_centroid(self.x, self.labels), norm=100.0, codes=200)
        norms = [np.linalg.norm(ks.sref_from_code(space, c).tokens) for c in range(200)]
        self.assertAlmostEqual(float(np.median(norms)), 100.0, delta=0.5)
        one = ks.sref_from_code(space, 5).tokens
        for sw in (0.5, 2.0):
            np.testing.assert_allclose(ks.sref_from_code(space, 5, sw).tokens, sw * one, rtol=1e-5, atol=1e-7)
        self.assertIsNone(ks.sref_from_code(space, 5, 0.0).tokens)

    def test_default_file_roundtrip_and_fallback(self) -> None:
        default = ks.calibrate(ks.fit_centroid(self.x, self.labels), norm=50.0, codes=50)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ks.save_space(self.space, folder)
            fallback = ks.load_space(folder, "default")
            np.testing.assert_array_equal(fallback.basis, self.space.basis)
            ks.save_space(default, folder, "default")
            loaded = ks.load_space(folder, "default")
            variant = ks.load_space(folder)
        np.testing.assert_array_equal(loaded.basis, default.basis)
        self.assertEqual((loaded.strength, loaded.encode), (default.strength, None))
        np.testing.assert_array_equal(variant.basis, self.space.basis)
        self.assertIsNotNone(variant.encode)
        code, _ = ks.nearest_code(variant, ks.code_coords(variant, 77), search=200)
        self.assertEqual(code, 77)


class TestGate(unittest.TestCase):
    """The step and block gates: gating nothing keeps the old mask, gating blocks only touches the style keys."""

    total, words, start, count, blocks = 40, 7, 10, 6, 28

    @staticmethod
    def old_mask(total: int, words: int, loosen: float, step: int) -> np.ndarray | None:
        """The mask the forward built before the gates existed."""
        if loosen and step < len(ks.LOOSEN_RAMP) and words > 0:
            mask = np.zeros(total)
            mask[:words] = -loosen * ks.LOOSEN_RAMP[step]
            return mask
        return None

    def test_no_gate_is_the_old_path(self) -> None:
        for loosen in (0.0, 1.5):
            for step in range(6):
                bias = ks.loosen_bias(self.total, self.words, loosen, step)
                old = self.old_mask(self.total, self.words, loosen, step)
                biases = ks.block_biases(bias, self.total, self.start, self.count, ks.Gate(), self.blocks)
                self.assertEqual(len(biases), self.blocks)
                for b in biases:
                    if old is None:
                        self.assertIsNone(b)
                    else:
                        np.testing.assert_array_equal(b, old)

    def test_block_gate_touches_only_style_keys(self) -> None:
        for loosen in (0.0, 1.5):
            bias = ks.loosen_bias(self.total, self.words, loosen, 0)
            biases = ks.block_biases(bias, self.total, self.start, self.count, ks.Gate(first_block=10), self.blocks)
            plain = np.zeros(self.total) if bias is None else bias
            for i, b in enumerate(biases):
                if i >= 10:
                    self.assertIs(b, bias)
                    continue
                keys = np.arange(self.total)
                inside = (keys >= self.start) & (keys < self.start + self.count)
                self.assertTrue(np.all(np.isneginf(b[inside])))
                np.testing.assert_array_equal(b[~inside], plain[~inside])

    def test_hide_does_not_mutate_and_zero_count_is_off(self) -> None:
        bias = ks.loosen_bias(self.total, self.words, 1.0, 0)
        before = bias.copy()
        ks.hide_keys(bias, self.total, self.start, self.count)
        np.testing.assert_array_equal(bias, before)
        off = ks.block_biases(bias, self.total, self.start, 0, ks.Gate(first_block=10), self.blocks)
        self.assertTrue(all(b is bias for b in off))

    def test_step_gate(self) -> None:
        gate = ks.Gate(first_step=2)
        self.assertEqual([ks.style_active(gate, s) for s in range(8)], [False, False] + [True] * 6)
        self.assertTrue(all(ks.style_active(ks.Gate(), s) for s in range(8)))


if __name__ == "__main__":
    unittest.main()
