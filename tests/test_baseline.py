import numpy as np
import pandas as pd
import pytest

from ecg_ptbxl.baseline import (
    CLASSES,
    FEATURES,
    calculate_metrics,
    extract_features,
    load_model,
    make_model,
    predict_signal,
    save_model,
)


def test_feature_order_and_shape():
    signal = np.tile(np.arange(12), (1000, 1))
    expected = np.column_stack((np.arange(12), np.zeros((12, 3)))).ravel()
    np.testing.assert_array_equal(extract_features(signal), expected)
    with pytest.raises(ValueError):
        extract_features(signal.T)
    signal = signal.astype(float)
    signal[0, 0] = np.nan
    with pytest.raises(ValueError):
        extract_features(signal)


def test_model_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(20, 48)), columns=FEATURES)
    y = np.tile(np.array([[0] * 5, [1] * 5]), (10, 1))
    model = make_model().fit(x, y)
    path = tmp_path / "model.pkl"
    save_model(model, path)
    probabilities = predict_signal(load_model(path), np.zeros((1000, 12)))
    assert tuple(probabilities) == CLASSES
    assert all(0 <= p <= 1 for p in probabilities.values())
    metrics = calculate_metrics(y, y.astype(float))
    assert (metrics[["ROC-AUC", "AP", "F1"]] == 1).all().all()
