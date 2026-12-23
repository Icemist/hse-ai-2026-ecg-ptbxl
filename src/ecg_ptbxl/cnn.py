"""Небольшая 1D-CNN для пяти суперклассов PTB-XL: часть 2 чекпоинта 3."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from torch import nn
from tqdm.auto import tqdm

from ecg_ptbxl.baseline import CLASSES, LEADS, calculate_metrics
from ecg_ptbxl.training_augmentations import AUGMENTATION_MODES, augment_normalized_batch

SIGNAL_LENGTH = 1000
SEEDS = (42, 7, 2024)


# ------------------------------------------------------------------ данные


def load_signals(
    records: pd.DataFrame, data_dir: Path, cache: Path | None = None, verbose: bool = True
) -> np.ndarray:
    """Сигналы (n, 1000, 12) в мВ и порядке отведений LEADS.

    Чтение 21 тыс. WFDB-файлов занимает минуты, поэтому результат кешируется в .npy.
    """
    if cache is not None and cache.exists():
        signals = np.load(cache)
        if signals.shape != (len(records), SIGNAL_LENGTH, len(LEADS)):
            raise ValueError("Кеш сигналов не совпадает по форме с метаданными")
        return signals

    signals = np.zeros((len(records), SIGNAL_LENGTH, len(LEADS)), dtype=np.float32)
    rows = tqdm(records.itertuples(index=False), total=len(records), disable=not verbose)
    for i, row in enumerate(rows):
        signal, info = wfdb.rdsamp(str(data_dir / row.filename_lr))
        names = [name.upper() for name in info["sig_name"]]
        if info["fs"] != 100 or len(names) != len(LEADS) or set(names) != set(LEADS):
            raise ValueError(f"Неожиданный формат ECG {row.ecg_id}")
        if any(unit != "mV" for unit in info["units"]):
            raise ValueError(f"Неожиданные единицы ECG {row.ecg_id}")
        signals[i] = signal[:, [names.index(lead) for lead in LEADS]]

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, signals)
    return signals


def make_arrays(
    records: pd.DataFrame, data_dir: Path, cache: Path | None = None, verbose: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """X (n, 12, 1000) в формате свёртки, Y (n, 5), имена разбиений, статистики стандартизации.

    Стандартизация по среднему и std каждого отведения считается только на train.
    """
    signals = load_signals(records, data_dir, cache, verbose=verbose)
    X = np.ascontiguousarray(signals.transpose(0, 2, 1))  # (n, отведения, время)
    split = records["split"].to_numpy()

    train = X[split == "train"]
    mean = train.mean(axis=(0, 2)).astype(np.float32)
    std = train.std(axis=(0, 2)).astype(np.float32)
    X -= mean[None, :, None]
    X /= std[None, :, None]

    Y = records[list(CLASSES)].to_numpy(dtype=np.float32)
    return X, Y, split, {"mean": mean, "std": std}


# ------------------------------------------------------------------ модель


@dataclass(frozen=True)
class TrainConfig:
    """Настройки для всех запусков"""

    epochs: int = 25
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5


DEFAULT_TRAIN_CONFIG = TrainConfig()


def _conv_block(n_in: int, n_out: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(n_in, n_out, kernel_size=kernel, stride=2, padding=kernel // 2),
        nn.BatchNorm1d(n_out),
        nn.ReLU(inplace=True),
    )


class ECGNet(nn.Module):
    """12 отведений → три свёрточных блока → среднее по времени → 5 логитов."""

    def __init__(self, n_leads: int = len(LEADS), n_classes: int = len(CLASSES), width: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            _conv_block(n_leads, width, 7),
            _conv_block(width, width * 2, 5),
            _conv_block(width * 2, width * 4, 3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width * 4, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


# ------------------------------------------------------------------ обучение и оценка


def predict_array(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """вероятности классов (n, 5) для сигналов (n, 12, 1000)"""
    device = next(model.parameters()).device
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            chunk = np.ascontiguousarray(X[start : start + batch_size])
            outputs.append(torch.sigmoid(model(torch.from_numpy(chunk).to(device))).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def macro_metrics(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """macro ROC-AUC / AP / F1 из бейзлайна"""
    return calculate_metrics(y, probabilities)[["ROC-AUC", "AP", "F1"]].mean().to_dict()


def train_model(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    config: TrainConfig = DEFAULT_TRAIN_CONFIG,
    *,
    seed: int,
    fraction: float = 1.0,
    device: str | None = None,
    augmentation: str = "none",
    scaler: Mapping[str, np.ndarray] | None = None,
    augmentation_probability: float = 0.5,
    epoch_callback: Callable[[dict[str, int | float]], None] | None = None,
) -> tuple[nn.Module, pd.DataFrame, int]:
    """обучает модель на случайной доле train, возвращает лучшее по val macro ROC-AUC состояние.
    доля train - первая перестановка из rng(seed)
    augmentation применяется только к train перед нормализацией со статистиками scaler.
    Без аугментаций scaler не требуется; прежние вызовы сохраняют поведение.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Доля train должна быть в интервале (0, 1]")
    if augmentation not in AUGMENTATION_MODES:
        raise ValueError(f"Неизвестный режим аугментации: {augmentation}")
    if not 0 <= augmentation_probability <= 1:
        raise ValueError("Вероятность аугментации должна быть от 0 до 1")
    if augmentation != "none" and scaler is None:
        raise ValueError("Для аугментации нужны mean/std из make_arrays")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n_subset = max(2, int(round(fraction * len(X_train))))
    subset = rng.permutation(len(X_train))[:n_subset]

    model = ECGNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best = {"score": -np.inf, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        for start in range(0, n_subset, config.batch_size):
            batch = subset[start : start + config.batch_size]
            if len(batch) < 2:  # BatchNorm требует больше одного примера
                continue
            batch_values = X_train[batch]
            if augmentation != "none":
                assert scaler is not None
                batch_values = augment_normalized_batch(
                    batch_values,
                    augmentation,
                    scaler["mean"],
                    scaler["std"],
                    seed=seed,
                    epoch=epoch,
                    record_indices=batch,
                    probability=augmentation_probability,
                )
            signals = torch.from_numpy(batch_values).to(device)
            logits = model(signals)
            loss = loss_fn(logits, torch.from_numpy(Y_train[batch]).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        score = macro_metrics(Y_val, predict_array(model, X_val))["ROC-AUC"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_roc_auc": score})
        if epoch_callback is not None:
            epoch_callback(history[-1].copy())
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= config.patience:
            break

    model.load_state_dict(best["state"])
    model.eval()
    return model, pd.DataFrame(history), best["epoch"]
