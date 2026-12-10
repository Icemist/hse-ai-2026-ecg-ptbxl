"""Relationships between diagnostic labels and patient split checks."""

from __future__ import annotations

from itertools import combinations
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def label_pair_tables(frame: pd.DataFrame) -> pd.DataFrame:
    """Count every 2x2 table and both groups' positive proportions for ten pairs."""
    values = frame[list(CLASSES)]
    if values.isna().any().any() or not values.isin([0, 1]).all().all():
        raise ValueError("Expected binary label values without missing data")
    rows = []
    for a, b in combinations(CLASSES, 2):
        counts = {
            f"n{x}{y}": int((frame[a].eq(x) & frame[b].eq(y)).sum()) for x in (0, 1) for y in (0, 1)
        }
        n0 = counts["n00"] + counts["n01"]
        n1 = counts["n10"] + counts["n11"]
        p0 = counts["n01"] / n0 if n0 else np.nan
        p1 = counts["n11"] / n1 if n1 else np.nan
        rows.append(
            {
                "A": a,
                "B": b,
                **counts,
                "n_A0": n0,
                "n_A1": n1,
                "P_B1_A0": p0,
                "P_B1_A1": p1,
                "разность_pp": 100 * (p1 - p0),
            }
        )
    return pd.DataFrame(rows)


def plot_label_correlations(frame: pd.DataFrame) -> Figure:
    correlations = frame[list(CLASSES)].corr()
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            value = cast(float, correlations.iloc[row, column])
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(value) > 0.5 else "black",
            )
    axis.set_xticks(range(len(CLASSES)), CLASSES)
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_title(f"Корреляции пяти бинарных меток; n={len(frame)} ЭКГ")
    figure.colorbar(image, ax=axis, label="Pearson / коэффициент phi для 0/1")
    figure.tight_layout()
    return figure


def plot_label_conditionals(table: pd.DataFrame) -> Figure:
    """Show P(B=0/1 | A) with denominators rather than just raw co-occurrence counts."""
    figure, axes = plt.subplots(2, 5, figsize=(18, 7), sharey=True)
    for axis, row in zip(axes.flat, table.itertuples(index=False), strict=True):
        positive = np.array([row.P_B1_A0, row.P_B1_A1], dtype=float) * 100
        negative = 100 - positive
        x = np.arange(2)
        axis.bar(x, negative, color="#c1cbd2", label="B=0")
        axis.bar(x, positive, bottom=negative, color="#d67b35", label="B=1")
        for index, value in enumerate(positive):
            if np.isfinite(value):
                axis.text(index, 103, f"{value:.2f}%", ha="center", fontsize=9)
        axis.set_xticks(x, [f"{row.A}=0\nn={row.n_A0}", f"{row.A}=1\nn={row.n_A1}"])
        axis.set_ylim(0, 112)
        axis.set_title(f"{row.B} при {row.A}\nОбе метки: {row.n11}", fontsize=10)
        axis.set_ylabel("Условная доля, %")
        axis.grid(axis="y", alpha=0.15)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper right", ncol=2)
    figure.suptitle("Доля B=1 указана над столбцом; каждая пара использует все записи")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return figure


def patient_split_audit(
    splits: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expose patient intersections even when all individual ECG IDs are different."""
    names = ("train", "validation", "test")
    if set(splits) != set(names):
        raise ValueError("Expected train, validation and test")
    rows = []
    patients = {}
    records = {}
    for name in names:
        group = splits[name]
        if group[["ecg_id", "patient_id"]].isna().any().any():
            raise ValueError("Missing ECG or patient identifiers")
        if not group["ecg_id"].is_unique:
            raise ValueError("Repeated ecg_id inside a split")
        patients[name] = set(group["patient_id"])
        records[name] = set(group["ecg_id"])
        rows.append({"выборка": name, "ЭКГ": len(group), "пациенты": len(patients[name])})
    intersections = []
    for first, second in combinations(names, 2):
        intersections.append(
            {
                "пара": f"{first} / {second}",
                "общие_пациенты": len(patients[first] & patients[second]),
                "общие_ЭКГ": len(records[first] & records[second]),
            }
        )
    return pd.DataFrame(rows).set_index("выборка"), pd.DataFrame(intersections).set_index("пара")
