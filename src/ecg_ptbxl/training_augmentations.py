"""Преобразования тренировочных ЭКГ перед общей нормализацией отведений."""

from __future__ import annotations

import numpy as np

from ecg_ptbxl.augmentations import (
    add_baseline_wander,
    add_gaussian_noise,
    scale_amplitude,
    shift_signal,
)

AUGMENTATION_MODES = ("none", "noise", "gain", "wander", "shift", "all")
COMPONENT_ORDER = ("noise", "gain", "wander", "shift")
PARAMETERS = {
    "noise_reference_snr_db": 30.0,
    "gain_factors": [0.95, 1.05],
    "wander_relative_amplitude": 0.1,
    "wander_frequency_hz": 0.3,
    "shift_samples": [-10, 10],
    "sample_rate": 100,
    "lead_consistent": True,
    "probability": 0.5,
    "component_order": list(COMPONENT_ORDER),
}


def _validate_options(mode: str, probability: float) -> None:
    if mode not in AUGMENTATION_MODES:
        raise ValueError(f"Неизвестный режим аугментации: {mode}")
    if not 0 <= probability <= 1:
        raise ValueError("Вероятность аугментации должна быть от 0 до 1")


def _transform_signal(signal: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    # Четыре seed заранее фиксируют одни реализации компонентов во всех режимах.
    seeds = rng.integers(0, 2**32, size=4, dtype=np.uint64)
    transformed = signal.copy()
    for index, name in enumerate(COMPONENT_ORDER):
        if mode not in (name, "all"):
            continue
        component_rng = np.random.default_rng(int(seeds[index]))
        if name == "noise":
            transformed = add_gaussian_noise(transformed, 30.0, component_rng, lead_consistent=True)
        elif name == "gain":
            factor = 1.0 + float(component_rng.choice([-1, 1])) * 0.05
            transformed = scale_amplitude(transformed, factor)
        elif name == "wander":
            transformed = add_baseline_wander(
                transformed, 100.0, 0.1, 0.3, component_rng, lead_consistent=True
            )
        else:
            transformed = shift_signal(transformed, int(component_rng.choice([-1, 1])) * 10)
    return np.asarray(transformed, dtype=np.float32)


def augment_training_signal(
    signal: np.ndarray, mode: str, rng: np.random.Generator, *, probability: float = 0.5
) -> np.ndarray:
    """Преобразовать копию сигнала 1000 x 12 в mV; all применяет четыре метода вместе."""
    _validate_options(mode, probability)
    if np.iscomplexobj(signal):
        raise ValueError("ЭКГ должна содержать действительные числа")
    values = np.asarray(signal, dtype=np.float32)
    if values.shape != (1000, 12) or not np.isfinite(values).all():
        raise ValueError("Ожидается конечный сигнал 1000 x 12")
    if mode == "none" or probability == 0 or rng.random() >= probability:
        return values.copy()
    return _transform_signal(values, mode, rng)


def augment_normalized_batch(
    batch: np.ndarray,
    mode: str,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    seed: int,
    epoch: int,
    record_indices: np.ndarray,
    probability: float = 0.5,
) -> np.ndarray:
    """Преобразовать копии выбранных train-строк, восстановив их масштаб в mV.

    mean/std берутся из make_arrays без пересчёта. Отдельный RNG зависит только
    от seed, эпохи и индекса исходной train-строки. Неизменённые строки остаются
    побитово равны входу; исходный batch и статистики не меняются.
    """
    _validate_options(mode, probability)
    values = np.asarray(batch, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (12, 1000):
        raise ValueError("Ожидается batch размера n x 12 x 1000")
    if not np.isfinite(values).all():
        raise ValueError("Batch должен содержать конечные значения")
    output = values.copy()
    if mode == "none" or probability == 0:
        return output
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if mean.shape != (12,) or std.shape != (12,):
        raise ValueError("Среднее и std должны содержать 12 значений")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Нужны конечные средние и строго положительные std")
    indices = np.asarray(record_indices)
    if indices.shape != (len(values),) or indices.dtype.kind not in "iu" or (indices < 0).any():
        raise ValueError("Нужен неотрицательный целый индекс для каждой train-строки")
    for row, record_index in enumerate(indices):
        rng = np.random.default_rng([seed, epoch, int(record_index)])
        if rng.random() >= probability:
            continue
        # make_arrays уже стандартизировал X; восстанавливаем физический масштаб
        # только на выбранной копии и после преобразования используем те же mean/std.
        raw = values[row].T * std[None, :] + mean[None, :]
        transformed = _transform_signal(raw, mode, rng)
        output[row] = ((transformed - mean[None, :]) / std[None, :]).T
    if not np.isfinite(output).all():
        raise ValueError("Аугментация дала неконечные значения")
    return output
