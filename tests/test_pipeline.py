"""
End-to-end unit & equivalence tests for `opus` and `gem` pipelines.

Runs with system Python (where numpy/scipy/sklearn/torch are installed) and
skips cleanly in minimal environments without scientific packages.
"""

import sys
from pathlib import Path
import pytest

np = pytest.importorskip("numpy")
scipy_signal = pytest.importorskip("scipy.signal")
scipy_stats = pytest.importorskip("scipy.stats")
torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "opus"))
sys.path.insert(0, str(REPO_ROOT / "gem"))

from opus.utils.features import (
    CSPExtractor,
    FrequencyFeatureExtractor,
    HjorthParameterExtractor,
    StatisticalFeatureExtractor,
)
from opus.utils.rocket_features import (
    MiniRocketTransformer,
    RocketClassifier,
    RocketTransformer,
    apply_kernel,
)
from opus.utils.preprocessing import EEGPreprocessor
from opus.utils.augmentation import EEGAugmentor
from opus.utils.advanced_augmentation import SpatialInterpolationAugmentor
from opus.utils.data_loader import LabelEncoder
from opus.models.ensemble import EnsembleClassifier
from gem.augmentations import AugmentationPipeline
from gem.dataset import get_train_val_files


def test_csp_extractor_equivalence_and_flat_signal_safety():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((24, 8, 128))
    y = np.repeat([0, 1, 2, 3], 6)

    csp = CSPExtractor(n_components=4, reg=0.01, log=True)
    feats = csp.fit_transform(X, y)
    assert feats.shape == (24, 16)
    assert np.all(np.isfinite(feats))

    # Flat all-zero signal must not produce NaN
    X_zero = np.zeros((4, 8, 128))
    feats_zero = csp.transform(X_zero)
    assert feats_zero.shape == (4, 16)
    assert np.all(np.isfinite(feats_zero))


def test_frequency_feature_extractor_matches_per_channel_reference():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4, 6, 300))

    for method in ("welch", "fft"):
        ext = FrequencyFeatureExtractor(method=method, relative=True)
        out = ext.transform(X)
        assert out.shape == (4, 6 * len(ext.bands))
        assert np.all((out >= 0.0) & (out <= 1.0 + 1e-9))

        # Verify numerical match with per-channel helper
        ref = np.zeros((4, 6, len(ext.bands)))
        for e in range(4):
            for c in range(6):
                freqs, psd = ext._compute_psd(X[e, c])
                total = np.sum(psd)
                for bi, br in enumerate(ext.bands.values()):
                    ref[e, c, bi] = ext._compute_band_power(freqs, psd, br) / (total + 1e-10)
        np.testing.assert_allclose(out, ref.reshape(4, -1), rtol=1e-6, atol=1e-8)


def test_hjorth_extractor_matches_reference_and_non_negative():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((5, 4, 128))
    X[0, 0] = 3.14  # Constant channel edge case

    ext = HjorthParameterExtractor()
    out = ext.transform(X)
    assert out.shape == (5, 4 * 3)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)

    # Check single channel exact formula
    x = X[1, 2]
    dx = np.diff(x)
    ddx = np.diff(dx)
    act = np.var(x)
    mob = np.sqrt(np.var(dx) / (act + 1e-10))
    comp = np.sqrt(np.var(ddx) / (np.var(dx) + 1e-10)) / (mob + 1e-10)
    np.testing.assert_allclose(out[1, 6:9], [act, mob, comp], rtol=1e-10, atol=1e-10)


def test_statistical_extractor_matches_reference():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3, 4, 100))
    ext = StatisticalFeatureExtractor(n_segments=4)
    out = ext.transform(X)
    assert out.shape == (3, 4 * 4 * 6)

    # Compare first epoch, first channel, first segment (indices 0..24)
    seg = X[0, 0, :25]
    expected = [
        np.mean(seg),
        np.std(seg),
        scipy_stats.skew(seg),
        scipy_stats.kurtosis(seg),
        np.max(seg),
        np.min(seg),
    ]
    np.testing.assert_allclose(out[0, :6], expected, rtol=1e-10, atol=1e-10)


def test_rocket_vectorized_matches_scalar_and_binary_proba_simplex():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((6, 4, 64))
    rt = RocketTransformer(num_kernels=5, random_state=7).fit(X)
    out = rt.transform(X)
    assert out.shape == (6, 5 * 4 * 2)

    weights, _, biases, dilations = rt.kernels_
    for s in range(6):
        fi = 0
        for k in range(5):
            for c in range(4):
                ppv, mx = apply_kernel(X[s, c], weights[k], int(dilations[k]), float(biases[k]))
                assert 0.0 <= ppv <= 1.0
                np.testing.assert_allclose(out[s, fi], ppv, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(out[s, fi + 1], mx, rtol=1e-12, atol=1e-12)
                fi += 2

    # MiniRocket fit_transform
    mr = MiniRocketTransformer(num_kernels=6, random_state=7)
    mr_out = mr.fit_transform(X)
    assert mr_out.shape == (6, 6 * 4)
    assert np.all((mr_out >= 0.0) & (mr_out <= 1.0))

    # Binary RocketClassifier predict_proba regression test (must be shape (N, 2) simplex)
    y_bin = np.array([0, 1, 0, 1, 0, 1])
    clf = RocketClassifier(num_kernels=6, use_mini=True, random_state=7).fit(X, y_bin)
    probs = clf.predict_proba(X)
    assert probs.shape == (6, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(6), atol=1e-6)


def test_ensemble_weighted_failure_simplex_and_stacking():
    class ConstModel:
        def __init__(self, p):
            self.p = np.array(p, dtype=np.float64)

        def predict_proba(self, X):
            return np.tile(self.p, (len(X), 1))

        def predict(self, X):
            return np.argmax(self.predict_proba(X), axis=1)

    class FailingModel:
        def predict_proba(self, X):
            raise RuntimeError("boom")

        def predict(self, X):
            raise RuntimeError("boom")

    X = np.zeros((5, 4, 16))

    # Weighted voting when model 0 fails must renormalize surviving weights (0.3, 0.5)
    ens = EnsembleClassifier(
        [("m0", FailingModel()), ("m1", ConstModel([0.8, 0.2])), ("m2", ConstModel([0.2, 0.8]))],
        voting="weighted",
        weights=[0.2, 0.3, 0.5],
    )
    probs = ens.predict_proba(X)
    expected = (0.3 / 0.8) * np.array([0.8, 0.2]) + (0.5 / 0.8) * np.array([0.2, 0.8])
    np.testing.assert_allclose(probs, np.tile(expected, (5, 1)), atol=1e-9)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), atol=1e-9)

    # Stacking regression test (previously crashed due to extra np.hstack flattening to 1D)
    y = np.array([0, 1, 0, 1, 0, 1])
    X_stack = np.zeros((6, 4, 16))
    m_a = ConstModel([0.7, 0.3])
    m_b = ConstModel([0.4, 0.6])
    ens_stack = EnsembleClassifier([("a", m_a), ("b", m_b)], voting="stacking")
    ens_stack.fit(X_stack, y)
    p_stack = ens_stack.predict_proba(X_stack)
    assert p_stack.shape == (6, 2)
    np.testing.assert_allclose(p_stack.sum(axis=1), np.ones(6), atol=1e-9)

    # Invalid weights must raise ValueError
    with pytest.raises(ValueError):
        EnsembleClassifier([("a", m_a), ("b", m_b)], voting="weighted", weights=[-1.0, 1.0])


def test_temporal_mask_short_signal_and_gem_augmentation():
    aug = EEGAugmentor(temporal_mask_max=50)
    short_x = torch.ones((4, 10))
    out = aug.temporal_mask(short_x)
    assert out.shape == (4, 10)
    assert torch.all(torch.isfinite(out))

    # gem AugmentationPipeline must handle both (C, T) and (1, C, T) without mutating input
    pipe = AugmentationPipeline(p=1.0)
    for shape in ((8, 32), (1, 8, 32)):
        arr = np.ones(shape, dtype=np.float32)
        orig = arr.copy()
        res = pipe(arr)
        assert res.shape == shape
        np.testing.assert_array_equal(arr, orig)


def test_spatial_interpolation_and_preprocessor_and_label_encoder():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((64, 128))
    orig = x.copy()
    sp = SpatialInterpolationAugmentor()
    aug = sp.augment(x)
    assert aug.shape == x.shape
    np.testing.assert_array_equal(x, orig)

    prep = EEGPreprocessor()
    z = prep.normalize(x, method="zscore")
    assert z.shape == x.shape
    np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-6)
    mm = prep.normalize(x, method="minmax")
    assert np.all((mm >= -1.0 - 1e-6) & (mm <= 1.0 + 1e-6))

    enc = LabelEncoder("primary")
    labels = np.array(["left_hand", "right_hand", "both_hands", "both_feet"])
    np.testing.assert_array_equal(enc.decode(enc.encode(labels)), labels)


def test_gem_get_train_val_files_edge_cases(tmp_path):
    for sid in range(1, 6):
        np.save(tmp_path / f"X_train_{sid}.npy", np.zeros((2, 4, 8)))

    train0, val0 = get_train_val_files(str(tmp_path), val_subjects=0)
    assert len(train0) == 5 and len(val0) == 0

    train2, val2 = get_train_val_files(str(tmp_path), val_subjects=2)
    assert len(train2) == 3 and len(val2) == 2
    assert set(train2).isdisjoint(set(val2))

    with pytest.raises(ValueError):
        get_train_val_files(str(tmp_path), val_subjects=6)
