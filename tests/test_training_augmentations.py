"""Проверки преобразований и их применения только к тренировочным данным."""

import numpy as np
import pandas as pd
import pytest

from ecg_ptbxl.training_augmentations import (
    augment_normalized_batch,
    augment_training_signal,
)


def sample_signal():
    return np.random.default_rng(42).normal(0, 0.3, size=(1000, 12)).astype(np.float32)


def limb_residuals(values):
    a, b = values[:, 0], values[:, 1]
    return np.column_stack(
        [
            values[:, 2] - (b - a),
            values[:, 3] + (a + b) / 2,
            values[:, 4] - (a - b / 2),
            values[:, 5] - (b - a / 2),
        ]
    )


def test_transforms_are_reproducible_without_mutating_input():
    signal = sample_signal()
    original = signal.copy()
    for mode in ("noise", "gain", "wander", "shift", "all"):
        first = augment_training_signal(signal, mode, np.random.default_rng(146), probability=1)
        second = augment_training_signal(signal, mode, np.random.default_rng(146), probability=1)
        np.testing.assert_array_equal(signal, original, err_msg=mode)
        np.testing.assert_array_equal(first, second, err_msg=mode)
        assert first.shape == signal.shape and np.isfinite(first).all(), mode
        assert not np.shares_memory(first, signal), mode
        assert not np.array_equal(first, signal), mode


def test_disabled_transform_preserves_samples_and_returns_a_copy():
    signal = sample_signal()
    for mode, probability in [("none", 1), ("all", 0)]:
        result = augment_training_signal(
            signal, mode, np.random.default_rng(1), probability=probability
        )
        np.testing.assert_array_equal(result, signal)
        assert not np.shares_memory(result, signal)
    with pytest.raises(ValueError):
        augment_training_signal(signal, "unsupported", np.random.default_rng(1))


def test_noise_and_wander_preserve_existing_limb_relation_residuals():
    signal = sample_signal()
    # Исходные отведения специально не согласованы: преобразование не должно
    # исправлять их заодно с добавлением согласованного возмущения.
    before = limb_residuals(signal.astype(np.float64))
    for mode in ("noise", "wander"):
        transformed = augment_training_signal(
            signal, mode, np.random.default_rng(146), probability=1
        )
        after = limb_residuals(transformed.astype(np.float64))
        np.testing.assert_allclose(after, before, atol=3e-7, rtol=0, err_msg=mode)


def test_gain_is_shared_across_leads_and_shift_does_not_wrap():
    signal = (0.1 + np.arange(12000).reshape(1000, 12) / 12000).astype(np.float32)
    gained = augment_training_signal(signal, "gain", np.random.default_rng(146), probability=1)
    factor = gained[500, 0] / signal[500, 0]
    assert np.isclose(factor, 0.95) or np.isclose(factor, 1.05)
    np.testing.assert_allclose(gained, signal * factor, atol=2e-7, rtol=1e-6)
    shifted = augment_training_signal(signal, "shift", np.random.default_rng(146), probability=1)
    if np.array_equal(shifted[10:], signal[:-10]):
        np.testing.assert_array_equal(shifted[:10], np.broadcast_to(signal[0], (10, 12)))
    else:
        np.testing.assert_array_equal(shifted[:-10], signal[10:])
        np.testing.assert_array_equal(shifted[-10:], np.broadcast_to(signal[-1], (10, 12)))


def test_gain_operates_in_mv_before_normalization_and_keeps_statistics():
    raw = np.stack([sample_signal(), sample_signal() + 0.2])
    mean = np.linspace(-0.4, 0.5, 12, dtype=np.float32)
    std = np.linspace(0.5, 1.5, 12, dtype=np.float32)
    before_mean, before_std = mean.copy(), std.copy()
    batch = ((raw - mean[None, None, :]) / std[None, None, :]).transpose(0, 2, 1).copy()
    before_batch = batch.copy()
    transformed = augment_normalized_batch(
        batch, "gain", mean, std, seed=146, epoch=1, record_indices=np.array([5, 9]), probability=1
    )
    reconstructed = transformed.transpose(0, 2, 1) * std[None, None, :] + mean[None, None, :]
    for original, changed in zip(raw, reconstructed, strict=True):
        factor = changed[500, 0] / original[500, 0]
        assert np.isclose(factor, 0.95) or np.isclose(factor, 1.05)
        np.testing.assert_allclose(changed, original * factor, atol=5e-7, rtol=2e-6)
    np.testing.assert_array_equal(batch, before_batch)
    np.testing.assert_array_equal(mean, before_mean)
    np.testing.assert_array_equal(std, before_std)


def test_record_randomness_is_independent_of_batch_order_and_changes_by_epoch():
    batch = np.random.default_rng(7).normal(size=(4, 12, 1000)).astype(np.float32)
    ids = np.array([101, 202, 303, 404])
    mean, std = np.zeros(12), np.ones(12)
    first = augment_normalized_batch(
        batch, "noise", mean, std, seed=146, epoch=1, record_indices=ids, probability=1
    )
    again = augment_normalized_batch(
        batch, "noise", mean, std, seed=146, epoch=1, record_indices=ids, probability=1
    )
    selection = np.array([3, 1])
    reordered = augment_normalized_batch(
        batch[selection],
        "noise",
        mean,
        std,
        seed=146,
        epoch=1,
        record_indices=ids[selection],
        probability=1,
    )
    next_epoch = augment_normalized_batch(
        batch, "noise", mean, std, seed=146, epoch=2, record_indices=ids, probability=1
    )
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(reordered, first[selection])
    assert not np.array_equal(first, next_epoch)


def test_unselected_normalized_rows_remain_bitwise_identical():
    batch = np.random.default_rng(42).normal(size=(16, 12, 1000)).astype(np.float32)
    original = batch.copy()
    mean = np.linspace(-0.43, 0.71, 12, dtype=np.float32)
    std = np.linspace(0.37, 1.83, 12, dtype=np.float32)
    ids = np.arange(len(batch))
    disabled = augment_normalized_batch(
        batch, "all", mean, std, seed=146, epoch=1, record_indices=ids, probability=0
    )
    mixed = augment_normalized_batch(
        batch, "noise", mean, std, seed=146, epoch=1, record_indices=ids, probability=0.5
    )
    np.testing.assert_array_equal(disabled, original)
    unchanged = np.all(mixed == original, axis=(1, 2))
    assert unchanged.any() and (~unchanged).any()
    np.testing.assert_array_equal(batch, original)
    assert not np.shares_memory(disabled, batch)


def test_scaler_uses_train_only_with_distinct_validation_and_test(monkeypatch):
    pytest.importorskip("torch")
    from ecg_ptbxl import cnn

    time = np.linspace(-1, 1, 1000, dtype=np.float32)[:, None]
    leads = np.arange(12, dtype=np.float32)[None, :]
    signals = np.stack(
        [time + leads, time + leads + 2, *[time + leads + 500] * 2, *[time + leads - 700] * 2]
    )
    split = np.array(["train", "train", "val", "val", "test", "test"])
    records = pd.DataFrame({"split": split})
    for column, name in enumerate(cnn.CLASSES):
        records[name] = (np.arange(6) + column) % 2
    monkeypatch.setattr(cnn, "load_signals", lambda *args, **kwargs: signals.copy())
    _, _, actual_split, scaler = cnn.make_arrays(records, data_dir=None, verbose=False)
    train = signals[:2].astype(np.float64).transpose(0, 2, 1)
    np.testing.assert_array_equal(actual_split, split)
    np.testing.assert_allclose(scaler["mean"], train.mean(axis=(0, 2)), atol=1e-6)
    np.testing.assert_allclose(scaler["std"], train.std(axis=(0, 2)), atol=1e-6)


def test_training_hook_never_sees_eval_data_and_best_epoch_uses_validation(monkeypatch):
    torch = pytest.importorskip("torch")
    from ecg_ptbxl import cnn

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(12, 5)

        def forward(self, values):
            return self.head(values.mean(dim=-1))

    monkeypatch.setattr(cnn, "ECGNet", TinyModel)
    train = np.random.default_rng(1).normal(size=(8, 12, 1000)).astype(np.float32)
    validation = np.full((4, 12, 1000), 50, dtype=np.float32)
    test = np.full((4, 12, 1000), -70, dtype=np.float32)
    snapshots = [array.copy() for array in (train, validation, test)]
    target_train = np.tile([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]], (4, 1)).astype(np.float32)
    target_val = target_train[:4].copy()
    augmented_batches, evaluated = [], []

    def augmentation_spy(batch, mode, mean, std, **kwargs):
        indices = kwargs["record_indices"]
        np.testing.assert_array_equal(batch, train[indices])
        augmented_batches.append(batch.copy())
        return batch + np.float32(0.1)

    original_predict = cnn.predict_array

    def prediction_spy(model, values, *args, **kwargs):
        evaluated.append(values.copy())
        return original_predict(model, values, *args, **kwargs)

    scores = iter([0.8, 0.7])

    def metric_spy(targets, probabilities):
        np.testing.assert_array_equal(targets, target_val)
        return {"ROC-AUC": next(scores)}

    monkeypatch.setattr(cnn, "augment_normalized_batch", augmentation_spy)
    monkeypatch.setattr(cnn, "predict_array", prediction_spy)
    monkeypatch.setattr(cnn, "macro_metrics", metric_spy)
    model, history, best_epoch = cnn.train_model(
        train,
        target_train,
        validation,
        target_val,
        cnn.TrainConfig(epochs=2, batch_size=4, patience=2),
        seed=42,
        device="cpu",
        augmentation="noise",
        scaler={"mean": np.zeros(12), "std": np.ones(12)},
    )
    assert len(augmented_batches) == 4
    assert len(evaluated) == 2
    for values in evaluated:
        np.testing.assert_array_equal(values, validation)
    assert best_epoch == 1 and history.val_roc_auc.tolist() == [0.8, 0.7]
    cnn.predict_array(model, test)
    assert len(augmented_batches) == 4
    np.testing.assert_array_equal(evaluated[-1], test)
    for actual, expected in zip((train, validation, test), snapshots, strict=True):
        np.testing.assert_array_equal(actual, expected)
