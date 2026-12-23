"""Reviewed metadata measurements and descriptive plots for PTB-XL 1.0.3."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
CLEAN_FIELDS = ("age_clean", "height_clean", "weight_clean")
FIELD_NAMES = {"age_clean": "Возраст, лет", "height_clean": "Рост, см", "weight_clean": "Вес, кг"}
PAIRS = (
    ("age_clean", "height_clean"),
    ("age_clean", "weight_clean"),
    ("height_clean", "weight_clean"),
)


@dataclass(frozen=True)
class ReviewedMeasurement:
    ecg_id: int
    patient_id: int
    age: int
    field: str
    value: float
    exclude: bool
    reason: str
    expected_height: float | None = None


# These are reviewed source records, not general medical reference ranges.
REVIEWED = (
    ReviewedMeasurement(
        6059,
        6064,
        63,
        "weight",
        5,
        True,
        "5 кг при возрасте 63 года и росте 173 см",
        expected_height=173,
    ),
    ReviewedMeasurement(
        7945,
        6212,
        77,
        "weight",
        5,
        True,
        "5 кг при возрасте 77 лет и росте 165 см",
        expected_height=165,
    ),
    ReviewedMeasurement(9317, 17006, 64, "height", 6, True, "6 см при возрасте 64 года"),
    ReviewedMeasurement(9384, 15676, 79, "height", 6, True, "6 см при возрасте 79 лет"),
    ReviewedMeasurement(15207, 9105, 86, "height", 6, True, "6 см при возрасте 86 лет"),
    ReviewedMeasurement(6266, 20132, 60, "height", 66, True, "66 см при возрасте 60 лет"),
    ReviewedMeasurement(6430, 4070, 46, "height", 67, True, "67 см при возрасте 46 лет"),
    ReviewedMeasurement(6481, 2133, 76, "height", 80, True, "80 см при возрасте 76 лет"),
    ReviewedMeasurement(15351, 12631, 84, "height", 90, True, "90 см при возрасте 84 года"),
    ReviewedMeasurement(
        15514, 12631, 84, "height", 90, True, "90 см повторяется у того же пациента"
    ),
    ReviewedMeasurement(18173, 4195, 64, "height", 93, True, "93 см при возрасте 64 года"),
    ReviewedMeasurement(
        4695,
        4798,
        82,
        "weight",
        17,
        True,
        "17 кг при возрасте 82 года и росте 175 см",
        expected_height=175,
    ),
    ReviewedMeasurement(
        10289,
        5336,
        2,
        "weight",
        12,
        False,
        "12 кг у ребёнка двух лет; взрослые ограничения не применяются",
        expected_height=85,
    ),
)


def _case_mask(frame: pd.DataFrame, case: ReviewedMeasurement) -> pd.Series:
    mask = (
        frame.ecg_id.eq(case.ecg_id)
        & frame.patient_id.eq(case.patient_id)
        & frame.age.eq(case.age)
        & frame[case.field].eq(case.value)
    )
    if case.expected_height is not None:
        mask &= frame.height.eq(case.expected_height)
    return mask.fillna(False)


def prepare_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve every source field/row and mask reviewed measurements separately."""
    required = {"ecg_id", "patient_id", "age", "height", "weight"}
    if not required.issubset(frame):
        raise ValueError(f"Missing metadata columns: {sorted(required.difference(frame.columns))}")
    if frame.ecg_id.isna().any() or not frame.ecg_id.is_unique:
        raise ValueError("ecg_id must identify one nonmissing metadata row")
    result = frame.copy(deep=True)
    result["age_anonymized"] = result.age.eq(300)
    result["age_clean"] = result.age.mask(result.age_anonymized)
    for field in ("height", "weight"):
        mask = pd.Series(False, index=result.index)
        for case in REVIEWED:
            if case.field == field and case.exclude:
                mask |= _case_mask(result, case)
        result[f"{field}_suspicious"] = mask
        result[f"{field}_clean"] = result[field].mask(mask)
    return result


def reviewed_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Record each reviewed decision, including retained child measurements."""
    rows = []
    for case in REVIEWED:
        selected = frame.loc[frame.ecg_id.eq(case.ecg_id)]
        for index, record in selected.iterrows():
            matches = bool(_case_mask(frame.loc[[index]], case).iloc[0])
            if not matches:
                decision = "Сохранено; контекст изменился, нужна повторная проверка"
            elif case.exclude:
                decision = f"NaN только в {case.field}_clean; исходное значение сохранено"
            else:
                decision = "Сохранено в исходном и очищенном поле"
            rows.append(
                {
                    **{
                        name: record[name]
                        for name in (
                            "ecg_id",
                            "patient_id",
                            "age",
                            "height",
                            "weight",
                            "site",
                            "device",
                        )
                        if name in record.index
                    },
                    "поле": case.field,
                    "значение": record[case.field],
                    "совпадает_контекст": matches,
                    "решение": decision,
                    "основание": case.reason,
                }
            )
    columns = [
        name
        for name in ("ecg_id", "patient_id", "age", "height", "weight", "site", "device")
        if name in frame.columns
    ]
    columns += ["поле", "значение", "совпадает_контекст", "решение", "основание"]
    return (
        pd.DataFrame(rows, columns=columns).sort_values(["ecg_id", "поле"]).reset_index(drop=True)
    )


def reviewed_patient_records(frame: pd.DataFrame) -> pd.DataFrame:
    """Show every available record of the reviewed patients, without imputing values."""
    cases = reviewed_measurements(frame)
    columns = [
        name
        for name in (
            "ecg_id",
            "patient_id",
            "age",
            "height",
            "weight",
            "site",
            "device",
            "height_suspicious",
            "weight_suspicious",
        )
        if name in frame.columns
    ]
    result = frame.loc[frame.patient_id.isin(cases.patient_id), columns].copy()
    result["ЭКГ_пациента"] = result.groupby("patient_id").ecg_id.transform("size")
    return result.sort_values(["patient_id", "ecg_id"]).reset_index(drop=True)


def metadata_quality(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field, flag in [
        ("age", "age_anonymized"),
        ("height", "height_suspicious"),
        ("weight", "weight_suspicious"),
    ]:
        rows.append(
            {
                "поле": field,
                "всего_ЭКГ": len(frame),
                "исходные_пропуски": int(frame[field].isna().sum()),
                "исходные_пропуски_pct": 100 * frame[field].isna().mean(),
                "отмечено_отдельно": int(frame[flag].sum()),
                "доступно_после_обработки": int(frame[f"{field}_clean"].notna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("поле")


def metadata_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in ("age", "height", "weight"):
        for column in (field, f"{field}_clean"):
            values = frame[column].dropna()
            q25, q75 = values.quantile([0.25, 0.75])
            iqr = q75 - q25
            rows.append(
                {
                    "поле": column,
                    "n": len(values),
                    "min": values.min(),
                    "mean": values.mean(),
                    "std": values.std(),
                    "p01": values.quantile(0.01),
                    "q25": q25,
                    "median": values.median(),
                    "q75": q75,
                    "p99": values.quantile(0.99),
                    "max": values.max(),
                    "кандидаты_по_IQR": int(
                        ((values < q25 - 1.5 * iqr) | (values > q75 + 1.5 * iqr)).sum()
                    ),
                }
            )
    return pd.DataFrame(rows).set_index("поле")


def plot_metadata_histograms(frame: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    for row, source in enumerate(("age", "height", "weight")):
        raw = frame[source].dropna()
        for column, field in enumerate((source, f"{source}_clean")):
            values = frame[field].dropna()
            bins = 35 if source == "age" else np.histogram_bin_edges(raw, bins=35)
            axis = axes[row, column]
            axis.hist(values, bins=bins, color="#3978a8", edgecolor="white")
            axis.set_title(f"{'Исходные' if column == 0 else 'Для анализа'}: n={len(values)}")
            axis.set_xlabel(FIELD_NAMES[f"{source}_clean"])
            axis.set_ylabel("Число записей ЭКГ")
            axis.text(
                0.98,
                0.95,
                f"Нет значения: {frame[field].isna().sum()}",
                transform=axis.transAxes,
                ha="right",
                va="top",
            )
    figure.suptitle("Исходные и обработанные метаданные; строки ЭКГ сохранены")
    return figure


def metadata_findings(frame: pd.DataFrame) -> str:
    height_count = int(frame.height_suspicious.sum())
    weight_count = int(frame.weight_suspicious.sum())
    medians = "; ".join(
        f"{FIELD_NAMES[field]}: {frame[field].median():.0f} (n={frame[field].notna().sum()})"
        for field in CLEAN_FIELDS
    )
    return (
        f"Возраст 300 отмечен отдельно у **{frame.age_anonymized.sum()}** ЭКГ. "
        f"В очищенных полях скрыты **{height_count}** измерений роста и "
        f"**{weight_count}** измерений веса из таблицы решений. "
        "Это консервативный выбор для описательных графиков сомнительных измерений, "
        "а не подтверждение медицинской ошибки. Причина и правильные значения неизвестны; "
        "никакие цифры и единицы измерения не угадывались.\n\n"
        f"Медианы доступных значений: {medians}. "
        "Рост и вес отсутствуют у большой части записей, поэтому эти распределения "
        "не описывают всех пациентов. Порог IQR в таблице служит только для поиска "
        "кандидатов и не используется как правило удаления. "
        "Вес 12 кг в ЭКГ 10289 оставлен: запись относится к ребёнку двух лет."
    )


def metadata_pair_samples(
    frame: pd.DataFrame, max_points: int = 2000, seed: int = 146
) -> dict[tuple[str, str], pd.DataFrame]:
    if max_points < 1:
        raise ValueError("max_points must be positive")
    targets = frame[list(CLASSES)]
    if targets.isna().any().any() or not targets.isin([0, 1]).all().all():
        raise ValueError("Expected five binary labels without missing values")
    samples = {}
    for pair in PAIRS:
        available = frame.dropna(subset=list(pair)).sort_values("ecg_id")
        samples[pair] = available.sample(min(max_points, len(available)), random_state=seed)
    return samples


def metadata_pair_counts(
    frame: pd.DataFrame, samples: dict[tuple[str, str], pd.DataFrame]
) -> pd.DataFrame:
    rows = []
    for label in CLASSES:
        for pair in PAIRS:
            available = frame.dropna(subset=list(pair))
            shown = samples[pair]
            rows.append(
                {
                    "метка": label,
                    "координаты": " / ".join(pair),
                    "доступно": len(available),
                    "нет_пары": len(frame) - len(available),
                    "показано": len(shown),
                    "0_доступно": int(available[label].eq(0).sum()),
                    "1_доступно": int(available[label].eq(1).sum()),
                    "0_показано": int(shown[label].eq(0).sum()),
                    "1_показано": int(shown[label].eq(1).sum()),
                }
            )
    return pd.DataFrame(rows).set_index(["метка", "координаты"])


def plot_metadata_pairs(
    frame: pd.DataFrame, samples: dict[tuple[str, str], pd.DataFrame]
) -> list[Figure]:
    figures = []
    for label in CLASSES:
        figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        for axis, pair in zip(axes, PAIRS, strict=True):
            x, y = pair
            available = frame.dropna(subset=[x, y])
            shown = samples[pair]
            for value, color in [(0, "#3779a6"), (1, "#e1842c")]:
                selected = shown.loc[shown[label].eq(value)]
                count = int(available[label].eq(value).sum())
                axis.scatter(
                    selected[x],
                    selected[y],
                    s=10,
                    alpha=0.35,
                    linewidths=0,
                    color=color,
                    label=f"{label}={value}: {len(selected)} / {count}",
                )
            for field, setter in [(x, axis.set_xlim), (y, axis.set_ylim)]:
                if len(available):
                    lower, upper = available[field].min(), available[field].max()
                    margin = max((upper - lower) * 0.03, 0.5)
                    setter(lower - margin, upper + margin)
            axis.set_xlabel(FIELD_NAMES[x])
            axis.set_ylabel(FIELD_NAMES[y])
            axis.set_title(
                f"Доступно {len(available)}, показано {len(shown)}; "
                f"нет пары {len(frame) - len(available)}",
                fontsize=10,
            )
            axis.legend(title="На графике / во всей доступной паре", fontsize=8, title_fontsize=8)
            axis.grid(alpha=0.15)
        figure.suptitle(f"Метаданные и метка {label}; общая подвыборка пары, seed 146")
        figures.append(figure)
    return figures
