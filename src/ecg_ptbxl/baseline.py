"""Reproducible statistical baseline for the five PTB-XL superclasses."""

from __future__ import annotations

import ast
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
FEATURES = tuple(f"{lead}_{stat}" for lead in LEADS for stat in ("mean", "std", "range", "diff"))
MODEL_VERSION = "logreg-stat48-v1"
THRESHOLD = 0.5


def extract_features(signal: np.ndarray) -> np.ndarray:
    """Return 48 features from a (1000, 12) signal in mV, canonical lead order."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.shape != (1000, 12) or not np.isfinite(signal).all():
        raise ValueError("Expected a finite 1000 x 12 ECG signal")
    return np.column_stack(
        (
            signal.mean(axis=0),
            signal.std(axis=0),
            np.ptp(signal, axis=0),
            np.abs(np.diff(signal, axis=0)).mean(axis=0),
        )
    ).ravel()


def prepare_records(data_dir: Path) -> pd.DataFrame:
    """Use the checkpoint 2 label mapping and official patient-level folds."""
    df = pd.read_csv(data_dir / "ptbxl_database.csv")
    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    mapping = scp.loc[scp["diagnostic"].eq(1), "diagnostic_class"].dropna().to_dict()
    codes = df["scp_codes"].map(ast.literal_eval)
    targets = codes.map(lambda row: {mapping[code] for code in row if code in mapping})
    for label in CLASSES:
        df[label] = targets.map(lambda row, label=label: int(label in row))
    df = df.loc[df[list(CLASSES)].sum(axis=1).gt(0)].copy()
    folds = {**dict.fromkeys(range(1, 9), "train"), 9: "val", 10: "test"}
    df["split"] = df["strat_fold"].map(folds)
    if df["split"].isna().any() or df["ecg_id"].duplicated().any():
        raise ValueError("Unexpected split or duplicated ECG ID")
    if df.groupby("patient_id")["split"].nunique().gt(1).any():
        raise ValueError("Patient leakage between splits")
    return df


def make_model() -> OneVsRestClassifier:
    return OneVsRestClassifier(
        Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ]
        )
    )


def calculate_metrics(y: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    predictions = probabilities >= THRESHOLD
    rows = []
    for i, label in enumerate(CLASSES):
        rows.append(
            {
                "class": label,
                "prevalence": float(y[:, i].mean()),
                "ROC-AUC": roc_auc_score(y[:, i], probabilities[:, i]),
                "AP": average_precision_score(y[:, i], probabilities[:, i]),
                "F1": f1_score(y[:, i], predictions[:, i], zero_division=0),
            }
        )
    return pd.DataFrame(rows).set_index("class")


def save_model(model: OneVsRestClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(
            {
                "version": MODEL_VERSION,
                "model": model,
                "classes": CLASSES,
                "features": FEATURES,
                "threshold": THRESHOLD,
            },
            handle,
        )


def load_model(path: Path) -> dict[str, Any]:
    """Only load trusted, locally generated artifacts (pickle is executable)."""
    with path.open("rb") as handle:
        artifact = pickle.load(handle)
    if (
        artifact["version"] != MODEL_VERSION
        or tuple(artifact["classes"]) != CLASSES
        or tuple(artifact["features"]) != FEATURES
        or artifact["threshold"] != THRESHOLD
    ):
        raise ValueError("Incompatible baseline artifact")
    return artifact


def predict_signal(artifact: dict[str, Any], signal: np.ndarray) -> dict[str, float]:
    features = pd.DataFrame([extract_features(signal)], columns=FEATURES)
    probabilities = artifact["model"].predict_proba(features)[0]
    return {label: float(p) for label, p in zip(CLASSES, probabilities, strict=True)}
