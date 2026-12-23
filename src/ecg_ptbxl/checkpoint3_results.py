"""Exports and saved error-analysis results for checkpoint 3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from ecg_ptbxl.baseline import CLASSES, LEADS, calculate_metrics, prepare_records


def prediction_frame(
    records: pd.DataFrame, targets: np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    """Export IDs, labels and predictions in the same record order."""
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    expected_shape = (len(records), len(CLASSES))
    if targets.shape != expected_shape or probabilities.shape != expected_shape:
        raise ValueError("Prediction dimensions do not match records")
    if not np.array_equal(records[list(CLASSES)].to_numpy(), targets):
        raise ValueError("Target order does not match records")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Expected binary labels")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Expected finite probabilities in [0, 1]")
    result = records[["ecg_id", "patient_id"]].reset_index(drop=True).copy()
    if result.isna().any().any() or result.ecg_id.duplicated().any():
        raise ValueError("Missing or duplicated record identifiers")
    for i, label in enumerate(CLASSES):
        result[f"true_{label}"] = targets[:, i].astype(int)
        result[f"prob_{label}"] = probabilities[:, i]
    return result


def load_error_results(
    root: Path, *, fresh: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use published tables, or calculate tables from a new complete prediction CSV.

    The published 30 examples are not a complete set of test predictions and are
    never used to recalculate the original ROC-AUC or AP.
    """
    if not fresh:
        directory = root / "reports/checkpoint3/final"
        return tuple(
            pd.read_csv(directory / name)
            for name in ("error_confusion.csv", "error_metrics.csv", "worst_errors.csv")
        )

    predictions = pd.read_csv(root / "outputs/cnn/predictions_test_seed42.csv")
    targets = predictions[[f"true_{label}" for label in CLASSES]].to_numpy()
    probabilities = predictions[[f"prob_{label}" for label in CLASSES]].to_numpy()
    records = predictions.rename(columns={f"true_{label}": label for label in CLASSES})
    predictions = prediction_frame(records, targets, probabilities)
    metrics = (
        calculate_metrics(targets, probabilities)
        .reset_index()
        .rename(columns={"ROC-AUC": "roc_auc", "AP": "ap", "F1": "f1"})
    )
    errors, worst = [], []
    for i, label in enumerate(CLASSES):
        y, p = targets[:, i], probabilities[:, i]
        predicted = p >= 0.5
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        errors.append(
            dict(zip(("class", "TN", "FP", "FN", "TP"), (label, tn, fp, fn, tp), strict=True))
        )
        metrics.loc[i, "precision"] = precision_score(y, predicted, zero_division=0)
        metrics.loc[i, "recall"] = recall_score(y, predicted, zero_division=0)
        if label in ("MI", "HYP", "NORM"):
            for kind, mask, ascending in (
                ("FN", (y == 1) & ~predicted, True),
                ("FP", (y == 0) & predicted, False),
            ):
                part = predictions.loc[mask].sort_values(f"prob_{label}", ascending=ascending)
                part = part.head(5).copy()
                part["case_class"], part["error_type"], part["test_row"] = label, kind, part.index
                worst.append(part)
    return pd.DataFrame(errors), metrics, pd.concat(worst, ignore_index=True)


def export_case_examples(root: Path, data_dir: Path) -> None:
    """Save four original ECG examples; this does not run or reconstruct a model."""
    import matplotlib.pyplot as plt
    import wfdb

    directory = root / "reports/checkpoint3/final"
    source = directory / "worst_errors.csv"
    worst = pd.read_csv(source)
    # Different records and error types from the 30 originally published examples.
    selection = (("MI", "FN", 1447), ("MI", "FP", 15526), ("HYP", "FN", 4167), ("NORM", "FP", 378))
    records = prepare_records(data_dir).set_index("ecg_id")
    rows, signals = [], []
    provenance = {
        "dataset": "PTB-XL 1.0.3, records100",
        "prediction_source": "reports/checkpoint3/final/worst_errors.csv",
        "prediction_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "description": "Четыре записи из 30 опубликованных примеров. Модель не запускалась.",
        "leads": ["II", "V2", "V5"],
        "records": [],
    }
    for label, kind, ecg_id in selection:
        case = worst.loc[
            worst.ecg_id.eq(ecg_id) & worst.case_class.eq(label) & worst.error_type.eq(kind)
        ].iloc[0]
        record = records.loc[ecg_id]
        if int(case.patient_id) != int(record.patient_id) or any(
            int(case[f"true_{c}"]) != int(record[c]) for c in CLASSES
        ):
            raise ValueError(f"Record metadata does not match saved case {ecg_id}")
        path = data_dir / record.filename_lr
        signal, info = wfdb.rdsamp(str(path))
        names = [name.upper() for name in info["sig_name"]]
        if info["fs"] != 100 or signal.shape != (1000, 12) or set(names) != set(LEADS):
            raise ValueError(f"Unexpected ECG format {ecg_id}")
        if any(unit != "mV" for unit in info["units"]):
            raise ValueError(f"Unexpected ECG units {ecg_id}")
        signals.append(signal[:, [names.index(lead) for lead in provenance["leads"]]])
        rows.append(
            {**case.to_dict(), "age": record.age, "sex": record.sex, "scp_codes": record.scp_codes}
        )
        provenance["records"].append(
            {
                "ecg_id": ecg_id,
                "filename_lr": record.filename_lr,
                "files": {
                    suffix: hashlib.sha256(path.with_suffix(suffix).read_bytes()).hexdigest()
                    for suffix in (".hea", ".dat")
                },
            }
        )
    pd.DataFrame(rows).to_csv(directory / "case_context.csv", index=False)
    fig, axes = plt.subplots(4, 2, figsize=(14, 11), layout="constrained")
    for (label, kind, ecg_id), signal, pair in zip(selection, signals, axes, strict=True):
        pair[0].plot(np.arange(1000) / 100, signal[:, 0], linewidth=0.8)
        pair[0].set(title=f"ECG {ecg_id}: {label} {kind}, lead II", xlabel="Time, s", ylabel="mV")
        for i, lead in enumerate(provenance["leads"]):
            pair[1].plot(np.arange(250) / 100, signal[:250, i], label=lead, linewidth=0.9)
        pair[1].set(title="First 2.5 seconds, original amplitudes", xlabel="Time, s", ylabel="mV")
        pair[1].legend(loc="upper right", ncol=3, fontsize=8)
        for ax in pair:
            ax.grid(alpha=0.25)
    fig.suptitle("Selected saved errors: raw ECG at 100 Hz, without filtering or augmentation")
    fig.savefig(directory / "case_signals.png", dpi=140)
    plt.close(fig)
    (directory / "case_context_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
