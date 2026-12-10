import numpy as np
import pytest
import torch

from ecg_ptbxl.baseline import CLASSES
from ecg_ptbxl.cnn import (
    SIGNAL_LENGTH,
    ECGNet,
    TrainConfig,
    macro_metrics,
    predict_array,
    train_model,
)


def synthetic_arrays(n: int = 24):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 12, SIGNAL_LENGTH)).astype(np.float32)
    Y = np.tile(np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=np.float32), (n // 2, 1))
    return X, Y


def test_model_output_shape_and_size():
    model = ECGNet()
    logits = model(torch.zeros(3, 12, SIGNAL_LENGTH))
    assert logits.shape == (3, len(CLASSES))
    assert sum(p.numel() for p in model.parameters()) < 500_000


def test_macro_metrics_bounds():
    X, Y = synthetic_arrays()
    metrics = macro_metrics(Y, np.tile(Y.mean(axis=0), (len(Y), 1)))
    assert set(metrics) == {"ROC-AUC", "AP", "F1"}
    assert all(0 <= value <= 1 for value in metrics.values())


def test_training_returns_best_epoch_and_valid_probabilities():
    X, Y = synthetic_arrays()
    config = TrainConfig(epochs=2, batch_size=8, patience=2)
    model, history, best_epoch = train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=0)
    assert len(history) >= 1 and best_epoch >= 1
    assert history["val_roc_auc"].between(0, 1).all()
    probabilities = predict_array(model, X[16:])
    assert probabilities.shape == (8, len(CLASSES))
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_same_seed_gives_same_result():
    X, Y = synthetic_arrays()
    config = TrainConfig(epochs=2, batch_size=8, patience=2)
    first, _, _ = train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=42, device="cpu")
    second, _, _ = train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=42, device="cpu")
    np.testing.assert_allclose(
        predict_array(first, X[16:]), predict_array(second, X[16:]), rtol=1e-6
    )


def test_fraction_takes_subset_of_train():
    X, Y = synthetic_arrays()
    config = TrainConfig(epochs=1, batch_size=8, patience=1)
    model, history, _ = train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=0, fraction=0.25)
    assert len(history) >= 1
    assert predict_array(model, X[16:]).shape == (8, len(CLASSES))
    with pytest.raises(ValueError):
        train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=0, fraction=1.5)
