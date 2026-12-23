import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fas import features as F  # noqa: E402
from fas import metrics as M  # noqa: E402
from fas.datasets import SyntheticFASGenerator, load_folder_dataset, make_synthetic_dataset  # noqa: E402
from fas.features import build_extractor  # noqa: E402
from fas.models import LinearSVM, LogisticRegression  # noqa: E402
from fas.pipeline import run_experiment  # noqa: E402


class TestLBP(unittest.TestCase):
    def test_p4_r1_hand_computed(self):
        # P=4, R=1: neighbours right(bit0), up(bit1), left(bit2), down(bit3); no interpolation
        img = np.array([[0, 7, 0],
                        [3, 5, 6],
                        [0, 2, 0]], float)
        # right 6>=5 ->1, up 7>=5 ->1, left 3<5 ->0, down 2<5 ->0  => 0b0011 = 3
        self.assertEqual(F.lbp_codes(img, P=4, R=1).tolist(), [[3]])

    def test_p8_r1_single_bright_right_neighbour(self):
        img = np.zeros((3, 3))
        img[1, 1] = 5
        img[1, 2] = 9  # right neighbour; interpolated diagonals stay < 5
        self.assertEqual(F.lbp_codes(img, 8, 1).tolist(), [[1]])

    def test_constant_and_extremes(self):
        self.assertTrue(np.all(F.lbp_codes(np.full((5, 5), 7.0), 8, 1) == 255))
        img = np.ones((3, 3))
        img[1, 1] = 10
        self.assertEqual(F.lbp_codes(img, 8, 1).tolist(), [[0]])

    def test_output_shape_radius2(self):
        self.assertEqual(F.lbp_codes(np.random.rand(10, 12), 8, 2).shape, (6, 8))

    def test_batch_equals_single(self):
        rng = np.random.default_rng(0)
        stack = rng.integers(0, 255, (3, 9, 9)).astype(float)
        batch = F.lbp_codes(stack, 8, 1.5)
        for i in range(3):
            np.testing.assert_array_equal(batch[i], F.lbp_codes(stack[i], 8, 1.5))

    def test_uniform_bins(self):
        lut = F.uniform_lut(8)
        self.assertEqual(F.n_uniform_bins(8), 59)
        self.assertEqual(len(np.unique(lut)), 59)
        self.assertEqual(int((lut < 58).sum()), 58)
        self.assertEqual(lut[0], 0)  # 00000000 is the first uniform pattern
        self.assertLess(lut[0b00000001], 58)
        self.assertLess(lut[0b00111000], 58)
        self.assertEqual(lut[0b01010101], 58)  # 8 transitions -> non-uniform

    def test_histogram_normalised(self):
        h = F.lbp_histogram(np.random.rand(16, 16), 8, 1, grid=2)
        self.assertEqual(h.shape, (4 * 59,))
        np.testing.assert_allclose(h.reshape(4, 59).sum(1), 1.0)

    def test_lpq_range(self):
        c = F.lpq_codes(np.random.rand(20, 20))
        self.assertEqual(c.shape, (14, 14))
        self.assertTrue(c.min() >= 0 and c.max() < 256)


class TestColour(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.img = rng.integers(0, 256, (8, 8, 3)).astype(np.uint8)
        self.img[0, 0] = [128, 128, 128]  # a gray pixel (S = 0)

    def test_hsv_vs_matplotlib(self):
        from matplotlib.colors import rgb_to_hsv
        np.testing.assert_allclose(F.rgb_to_hsv(self.img), rgb_to_hsv(self.img / 255.0), atol=1e-9)

    def test_ycbcr_vs_pil(self):
        from PIL import Image
        ref = np.asarray(Image.fromarray(self.img).convert("YCbCr"), float)
        self.assertLessEqual(np.abs(F.rgb_to_ycbcr(self.img) - ref).max(), 1.0)

    def test_gray_vs_pil(self):
        from PIL import Image
        ref = np.asarray(Image.fromarray(self.img).convert("L"), float)
        self.assertLessEqual(np.abs(F.rgb_to_gray(self.img) - ref).max(), 1.0)

    def test_known_values(self):
        px = np.array([[[255, 0, 0], [0, 0, 255], [255, 255, 255]]], np.uint8)
        np.testing.assert_allclose(F.rgb_to_hsv(px)[0], [[0, 1, 1], [2 / 3, 1, 1], [0, 0, 1]], atol=1e-12)
        np.testing.assert_allclose(F.rgb_to_ycbcr(px)[0, 2], [255, 128, 128], atol=1e-3)


class TestMetrics(unittest.TestCase):
    def test_apcer_bpcer_acer_hand(self):
        scores = np.array([0.9, 0.8, 0.4, 0.7, 0.2, 0.6, 0.1, 0.3])
        labels = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        types = ["bona_fide"] * 3 + ["print", "print", "replay", "replay", "replay"]
        r = M.pad_report(scores, labels, types, threshold=0.5)
        # bona fide 0.4 rejected -> BPCER 1/3
        self.assertAlmostEqual(r["BPCER"], 1 / 3)
        self.assertAlmostEqual(r["APCER_print"], 1 / 2)      # 0.7 accepted
        self.assertAlmostEqual(r["APCER_replay"], 1 / 3)     # 0.6 accepted
        self.assertAlmostEqual(r["APCER_max"], 1 / 2)
        self.assertAlmostEqual(r["APCER_pooled"], 2 / 5)
        self.assertAlmostEqual(r["ACER"], (1 / 2 + 1 / 3) / 2)
        self.assertAlmostEqual(r["HTER"], (2 / 5 + 1 / 3) / 2)

    def test_threshold_is_inclusive(self):
        self.assertEqual(M.apcer([0.5], 0.5), 1.0)
        self.assertEqual(M.bpcer([0.5], 0.5), 0.0)

    def test_eer_perfect_separator(self):
        e, t = M.eer([2.0, 3.0, 4.0], [-1.0, 0.0, 1.0])
        self.assertEqual(e, 0.0)
        self.assertTrue(1.0 < t <= 2.0)
        self.assertAlmostEqual(M.auc([2.0, 3.0], [0.0, 1.0]), 1.0)

    def test_eer_overlap(self):
        # at t=3: attacks >= 3 -> {6} (1/4); bona fide < 3 -> {2} (1/4)  => EER 0.25
        e, t = M.eer([2, 3, 4, 5], [0, 1, 2.5, 6])
        self.assertAlmostEqual(e, 0.25)
        self.assertEqual(t, 3.0)
        # reversed scores -> EER 1, AUC 0
        self.assertAlmostEqual(M.auc([0, 1], [2, 3]), 0.0)

    def test_auc_random_is_half(self):
        rng = np.random.default_rng(0)
        self.assertAlmostEqual(M.auc(rng.normal(size=4000), rng.normal(size=4000)), 0.5, delta=0.03)


class TestModels(unittest.TestCase):
    def test_linear_models_separate(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(1, 1, (100, 5)), rng.normal(-1, 1, (100, 5))])
        y = np.r_[np.ones(100), np.zeros(100)].astype(int)
        for cls in (LogisticRegression, LinearSVM):
            clf = cls(C=1.0, sqrt_features=False).fit(X, y)
            acc = np.mean(clf.predict(X) == y)
            self.assertGreater(acc, 0.9, cls.__name__)


class TestData(unittest.TestCase):
    def test_synthetic_deterministic(self):
        a = make_synthetic_dataset(3, 2, size=32, seed=7)
        b = make_synthetic_dataset(3, 2, size=32, seed=7)
        c = make_synthetic_dataset(3, 2, size=32, seed=8)
        for s in a:
            for x, y in zip(a[s].images, b[s].images):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(a[s].attack_types, ["bona_fide"] * 3 + ["print"] * 2 + ["replay"] * 2)
        self.assertFalse(np.array_equal(a["train"].images[0], c["train"].images[0]))
        self.assertFalse(np.array_equal(a["train"].images[0], a["test"].images[0]))

    def test_image_format(self):
        im = SyntheticFASGenerator(size=40).sample(np.random.default_rng(0), "replay")
        self.assertEqual(im.shape, (40, 40, 3))
        self.assertEqual(im.dtype, np.uint8)

    def test_folder_loader_roundtrip_and_errors(self):
        from PIL import Image
        gen = SyntheticFASGenerator(size=24)
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                load_folder_dataset(os.path.join(d, "missing"))
            for split in ("train", "devel", "test"):
                for sub, kind in (("real", "bona_fide"), ("attack/print", "print")):
                    os.makedirs(os.path.join(d, split, sub))
                    for i in range(2):
                        Image.fromarray(gen.sample(rng, kind)).save(os.path.join(d, split, sub, f"{i}.png"))
            ds = load_folder_dataset(d, size=24)
            self.assertEqual(ds["test"].summary(), {"bona_fide": 2, "print": 2})
            self.assertEqual(ds["train"].images[0].shape, (24, 24, 3))


class TestPipeline(unittest.TestCase):
    def test_end_to_end_tiny(self):
        splits = make_synthetic_dataset(16, 8, size=32, seed=3)
        for spec in ("gray", "hsv+ycbcr+fft", "lpq-gray"):
            r = run_experiment(build_extractor(spec), splits, classifier="svm", Cs=(0.1,))
            t = r["test"]
            for k in ("APCER_print", "APCER_replay", "APCER_max", "BPCER", "ACER", "HTER", "EER_on_this_set"):
                self.assertTrue(0.0 <= t[k] <= 1.0, (spec, k, t[k]))
            self.assertEqual(len(r["scores"]["test"]), 32)

    def test_cnn_stub(self):
        with self.assertRaises(NotImplementedError):
            F.CNNExtractor()

    def test_feature_dims(self):
        img = np.zeros((32, 32, 3), np.uint8)
        self.assertEqual(build_extractor("gray").transform([img]).shape, (1, 2 * 59))
        self.assertEqual(build_extractor("hsv+ycbcr").transform([img]).shape, (1, 6 * 2 * 59))


if __name__ == "__main__":
    unittest.main()
