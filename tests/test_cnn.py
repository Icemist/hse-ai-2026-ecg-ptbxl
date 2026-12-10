import numpy as np
import pytest
import torch

from ecg_ptbxl.baseline import CLASSES
from ecg_ptbxl.cnn import (
    AUGMENTATIONS,
    SIGNAL_LENGTH,
    ECGNet,
    TrainConfig,
    apply_augmentation,
    confusion_for_class,
    load_model,
    predict_array,
    predict_signal,
    save_model,
    time_shift,
    train_model,
)


def synthetic_batch(n: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(scale=0.1, size=(n, 12, SIGNAL_LENGTH)).astype(np.float32)


def test_augmentations_keep_shape_dtype_and_scale():
    rng = np.random.default_rng(0)
    batch = synthetic_batch()
    for name, transform in AUGMENTATIONS.items():
        output = transform(batch.copy(), rng)
        assert output.shape == batch.shape, name
        assert np.issubdtype(output.dtype, np.floating), name
        assert np.isfinite(output).all(), name
        assert 0.5 * np.abs(batch).max() < np.abs(output).max() < 5 * np.abs(batch).max(), name
    combined = apply_augmentation(batch.copy(), tuple(AUGMENTATIONS), rng)
    assert combined.shape == batch.shape and combined.dtype == np.float32


def test_augmentation_without_names_is_identity():
    batch = synthetic_batch()
    np.testing.assert_array_equal(apply_augmentation(batch, (), np.random.default_rng(0)), batch)


def test_time_shift_is_circular():
    batch = np.tile(np.arange(SIGNAL_LENGTH, dtype=np.float32), (2, 12, 1))
    shifted = time_shift(batch, np.random.default_rng(0), max_shift=100)
    assert shifted.shape == batch.shape
    np.testing.assert_array_equal(np.sort(shifted, axis=-1), np.sort(batch, axis=-1))


def test_model_output_shape_and_size():
    model = ECGNet()
    logits = model(torch.zeros(3, 12, SIGNAL_LENGTH))
    assert logits.shape == (3, len(CLASSES))
    assert sum(p.numel() for p in model.parameters()) < 500_000


def test_training_returns_best_epoch_and_valid_probabilities():
    n = 24
    X = synthetic_batch(n)
    Y = np.tile(np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=np.float32), (n // 2, 1))
    config = TrainConfig(epochs=2, batch_size=8, patience=2)
    model, history, best_epoch = train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=0)
    assert len(history) >= 1 and best_epoch >= 1
    assert history["val_roc_auc"].between(0, 1).all()
    probabilities = predict_array(model, X[16:])
    assert probabilities.shape == (8, len(CLASSES))
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    with pytest.raises(ValueError):
        train_model(X[:16], Y[:16], X[16:], Y[16:], config, seed=0, augmentation=("unknown",))


def test_confusion_for_class_counts():
    y = np.array([[1], [1], [0], [0], [0]])
    probabilities = np.array([[0.9], [0.2], [0.7], [0.1], [0.4]])
    assert confusion_for_class(y, probabilities, 0).tolist() == [[2, 1], [1, 1]]


def test_artifact_roundtrip(tmp_path):
    model = ECGNet()
    scaler = {"mean": np.zeros(12, dtype=np.float32), "std": np.ones(12, dtype=np.float32)}
    path = tmp_path / "cnn.pt"
    save_model(model, scaler, path, seed=0, augmentation=["noise"])

    artifact = load_model(path)
    signal = synthetic_batch(1)[0].T.copy()
    probabilities = predict_signal(artifact, signal)
    assert tuple(probabilities) == CLASSES
    assert all(0 <= p <= 1 for p in probabilities.values())
    np.testing.assert_allclose(list(probabilities.values()), predict_array(model, signal.T[None])[0])
    with pytest.raises(ValueError):
        predict_signal(artifact, signal.T)
