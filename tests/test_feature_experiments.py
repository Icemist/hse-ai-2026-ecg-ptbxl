import numpy as np
import pandas as pd

from ecg_ptbxl.baseline import CLASSES, FEATURES, extract_features
from ecg_ptbxl.feature_experiments import (
    EXTENDED_FEATURES,
    FRACTIONS,
    RHYTHM_FEATURES,
    extract_extended_features,
    run_learning_curves,
    subset_indices,
)


def test_periodicity_features():
    time = np.arange(1000) / 100
    signal = np.column_stack([np.sin(2 * np.pi * time / 0.8)] * 12)
    features = extract_extended_features(signal)
    assert features.shape == (108,)
    assert len(EXTENDED_FEATURES) == len(set(EXTENDED_FEATURES)) == 108
    np.testing.assert_array_equal(features[:48], extract_features(signal))
    rhythm = features[48:72].reshape(12, 2)
    np.testing.assert_allclose(rhythm[:, 0], 0.8, atol=0.02)
    assert (rhythm[:, 1] > 0.8).all()
    spectral = features[72:].reshape(12, 3)
    np.testing.assert_allclose(spectral.sum(axis=1), 1.0)
    assert (spectral[:, 0] > 0.99).all()


def test_flat_signal():
    features = extract_extended_features(np.ones((1000, 12)))
    assert np.isfinite(features).all()
    np.testing.assert_array_equal(features[len(FEATURES) :], 0.0)
    assert len(RHYTHM_FEATURES) == 24


def test_nested_cnn_subsets():
    n_train = 17084
    expected = np.random.default_rng(42).permutation(n_train)
    for fraction, count in zip(FRACTIONS, (1708, 4271, 8542, 17084), strict=True):
        np.testing.assert_array_equal(subset_indices(n_train, fraction), expected[:count])


def test_learning_curve_shapes():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(240, 108)), columns=EXTENDED_FEATURES)
    y = pd.DataFrame(np.tile([[0] * 5, [1] * 5], (120, 1)), columns=CLASSES)
    split = pd.Series(["train"] * 160 + ["val"] * 40 + ["test"] * 40)
    curve, per_class = run_learning_curves(x, y, split)
    assert len(curve) == 24
    assert len(per_class) == 30
    assert curve[["ROC-AUC", "AP", "F1"]].notna().all().all()
