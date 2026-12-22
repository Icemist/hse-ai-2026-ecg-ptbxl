"""Additional signal features and matched learning curves for Checkpoint 3."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ecg_ptbxl.baseline import (
    FEATURES,
    LEADS,
    calculate_metrics,
    extract_features,
    make_model,
)

SAMPLING_RATE = 100
FRACTIONS = (0.10, 0.25, 0.50, 1.0)
SEED = 42

RHYTHM_FEATURES = tuple(f"{lead}_{stat}" for lead in LEADS for stat in ("acf_period_s", "acf_peak"))
SPECTRAL_FEATURES = tuple(
    f"{lead}_{stat}" for lead in LEADS for stat in ("power_0_5_5", "power_5_15", "power_15_40")
)
EXTENDED_FEATURES = FEATURES + RHYTHM_FEATURES + SPECTRAL_FEATURES
FEATURE_SETS = {
    "LR amplitude (48)": FEATURES,
    "LR amplitude + rhythm (72)": FEATURES + RHYTHM_FEATURES,
    "LR amplitude + rhythm + spectrum (108)": EXTENDED_FEATURES,
}


def extract_extended_features(signal: np.ndarray) -> np.ndarray:
    """Calculate original 48, 24 autocorrelation and 36 spectral features.

    ACF peak lag is a periodicity proxy, not a clinically validated RR interval.
    An absent positive local maximum is represented by (0, 0).
    Relative powers are zero for an exactly flat signal.
    """
    base = extract_features(signal)
    centered = np.asarray(signal, dtype=np.float64) - np.mean(signal, axis=0)

    # Zero padding makes FFT autocorrelation equivalent to linear correlation.
    fft = np.fft.rfft(centered, n=2048, axis=0)
    acf = np.fft.irfft(np.abs(fft) ** 2, n=2048, axis=0)[: 201 + 1]
    energy = acf[0].copy()
    acf = np.divide(acf, energy, out=np.zeros_like(acf), where=energy > 0)

    # Positive local maxima between 0.30 and 2.00 seconds, inclusive.
    lags = np.arange(30, 201)
    scores = acf[lags]
    peaks = (scores > acf[lags - 1]) & (scores >= acf[lags + 1]) & (scores > 0)
    candidates = np.where(peaks, scores, -np.inf)
    best = candidates.argmax(axis=0)
    leads = np.arange(len(LEADS))
    valid = peaks[best, leads]
    period = np.where(valid, lags[best] / SAMPLING_RATE, 0.0)
    strength = np.where(valid, scores[best, leads], 0.0)
    rhythm = np.column_stack((period, strength)).ravel()

    # Hann-window periodogram; band powers relative to 0.5–40 Hz power.
    window = np.hanning(len(centered))[:, None]
    power = np.abs(np.fft.rfft(centered * window, axis=0)) ** 2
    freq = np.fft.rfftfreq(len(centered), d=1 / SAMPLING_RATE)
    bands = ((0.5, 5), (5, 15), (15, 40))
    band_power = np.column_stack(
        [
            power[(freq >= low) & ((freq < high) if high < 40 else (freq <= high))].sum(axis=0)
            for low, high in bands
        ]
    )
    total = band_power.sum(axis=1, keepdims=True)
    relative = np.divide(band_power, total, out=np.zeros_like(band_power), where=total > 0)
    return np.concatenate((base, rhythm, relative.ravel()))


def subset_indices(n_train: int, fraction: float, seed: int = SEED) -> np.ndarray:
    """Match the nested record subsets in cnn.train_model exactly."""
    if n_train < 2 or not 0 < fraction <= 1:
        raise ValueError("Expected at least two records and fraction in (0, 1]")
    size = max(2, int(round(fraction * n_train)))
    return np.random.default_rng(seed).permutation(n_train)[:size]


def run_learning_curves(
    features: pd.DataFrame, targets: pd.DataFrame, split: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit identical LR pipelines on matched subsets and evaluate fixed val/test."""
    if not features.index.equals(targets.index) or not features.index.equals(split.index):
        raise ValueError("Feature, target and split indices must match")
    train_ids = split.index[split.eq("train")]
    rows = []
    per_class = []
    for fraction in FRACTIONS:
        subset = train_ids[subset_indices(len(train_ids), fraction)]
        for label, columns in FEATURE_SETS.items():
            model = make_model().fit(features.loc[subset, list(columns)], targets.loc[subset])
            for name in ("val", "test"):
                ids = split.index[split.eq(name)]
                probabilities = model.predict_proba(features.loc[ids, list(columns)])
                metrics = calculate_metrics(targets.loc[ids].to_numpy(), probabilities)
                info = {
                    "model": label,
                    "n_features": len(columns),
                    "fraction": fraction,
                    "n_train": len(subset),
                    "seed": SEED,
                    "split": name,
                }
                rows.append({**info, **metrics[["ROC-AUC", "AP", "F1"]].mean().to_dict()})
                if fraction == 1.0:
                    per_class.append(metrics.reset_index().assign(**info))
    return pd.DataFrame(rows), pd.concat(per_class, ignore_index=True)
