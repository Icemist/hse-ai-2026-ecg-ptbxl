"""Compare existing ECG quality measurements across the five binary labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ecg_ptbxl.baseline import CLASSES

SIGNAL_METRICS = {
    "range_mV": "Амплитудный размах, mV",
    "baseline_range_mV": "Размах медленной составляющей, mV",
    "highfreq_rms_mV": "RMS быстрых изменений, mV",
    "max_constant_seconds": "Длина постоянного участка, с",
}


def combine_signal_measurements(
    tables: Mapping[str, pd.DataFrame], labels: pd.DataFrame
) -> pd.DataFrame:
    """Align each measurement by ECG and lead, then attach record-level labels.

    Tables contain the existing notebook measurements. No ECG is removed, and
    no averaging across the twelve leads is used to create extra observations.
    """
    keys = ["ecg_id", "lead"]
    if set(tables) != set(SIGNAL_METRICS):
        raise ValueError("Provide all four signal measurements")
    if labels["ecg_id"].duplicated().any():
        raise ValueError("Labels must contain one row per ECG")
    values = labels[list(CLASSES)].to_numpy()
    if not np.isin(values, [0, 1]).all():
        raise ValueError("Expected five binary target columns")

    combined: pd.DataFrame | None = None
    for metric, frame in tables.items():
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"Duplicated or missing ECG/lead key for {metric}")
        current = frame[[*keys, metric]].copy()
        if not np.isfinite(current[metric].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite measurement: {metric}")
        if combined is None:
            combined = current
        else:
            combined = combined.merge(current, on=keys, how="outer", validate="one_to_one")
    assert combined is not None
    if combined[list(SIGNAL_METRICS)].isna().any().any():
        raise ValueError("Measurement tables cover different ECG/lead pairs")
    if set(combined["ecg_id"]) != set(labels["ecg_id"]):
        raise ValueError("Measurements and labels cover different ECG records")
    lead_sets = combined.groupby("ecg_id")["lead"].agg(frozenset)
    if lead_sets.nunique() != 1:
        raise ValueError("ECG records have different lead sets")
    return combined.merge(
        labels[["ecg_id", "patient_id", *CLASSES]], on="ecg_id", validate="many_to_one"
    )


def summarize_signal_groups(features: pd.DataFrame) -> pd.DataFrame:
    """Return counts and quartiles for each class/value/lead/measurement group."""
    rows = []
    for label in CLASSES:
        for value in (0, 1):
            part = features.loc[features[label].eq(value)]
            for lead, group in part.groupby("lead", sort=False):
                for metric in SIGNAL_METRICS:
                    q25, median, q75 = group[metric].quantile([0.25, 0.5, 0.75])
                    rows.append(
                        {
                            "class": label,
                            "value": value,
                            "lead": lead,
                            "metric": metric,
                            "n_records": group["ecg_id"].nunique(),
                            "n_patients": group["patient_id"].nunique(),
                            "q25": q25,
                            "median": median,
                            "q75": q75,
                        }
                    )
    return pd.DataFrame(rows)


def median_group_differences(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare label presence with absence within the same lead and metric."""
    index = ["class", "lead", "metric"]
    absent = summary.loc[summary["value"].eq(0), [*index, "median", "n_records"]]
    present = summary.loc[summary["value"].eq(1), [*index, "median", "n_records"]]
    result = absent.merge(present, on=index, suffixes=("_0", "_1"), validate="one_to_one")
    result["difference_1_minus_0"] = result["median_1"] - result["median_0"]
    return result


def plot_signal_distributions(features: pd.DataFrame, lead: str = "II"):
    """Empirical distributions use every ECG of a preselected single lead."""
    import matplotlib.pyplot as plt

    selected = features.loc[features["lead"].eq(lead)]
    if selected.empty:
        raise ValueError(f"Unknown lead: {lead}")
    fig, axes = plt.subplots(4, 5, figsize=(18, 12))
    for row, (metric, title) in enumerate(SIGNAL_METRICS.items()):
        for col, label in enumerate(CLASSES):
            ax = axes[row, col]
            for value, color in [(0, "#2563eb"), (1, "#d97706")]:
                values = np.sort(selected.loc[selected[label].eq(value), metric].to_numpy())
                if len(values):
                    ax.step(
                        values,
                        np.arange(1, len(values) + 1) / len(values),
                        where="post",
                        color=color,
                        lw=1.2,
                        label=f"{value}: n={len(values)}",
                    )
            if metric != "max_constant_seconds":
                ax.set_xscale("symlog", linthresh=0.01)
            ax.set(title=label, xlabel=title, ylim=(0, 1.02))
            if col == 0:
                ax.set_ylabel("Накопленная доля ЭКГ")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Распределения по диагностическим меткам, отведение {lead}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def plot_median_differences(differences: pd.DataFrame, lead_order: Sequence[str]):
    """Show all leads without pooling them as independent patient observations."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    for ax, (metric, title) in zip(axes.flat, SIGNAL_METRICS.items(), strict=True):
        table = differences.loc[differences["metric"].eq(metric)].pivot(
            index="lead", columns="class", values="difference_1_minus_0"
        )
        table = table.reindex(index=list(lead_order), columns=list(CLASSES))
        sns.heatmap(table, center=0, cmap="vlag", annot=True, fmt=".3f", ax=ax)
        ax.set(title=title, xlabel="Метка", ylabel="Отведение")
    fig.suptitle("Разность медиан: метка 1 минус метка 0")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
