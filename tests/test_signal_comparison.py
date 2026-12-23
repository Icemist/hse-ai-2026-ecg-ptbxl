import numpy as np
import pandas as pd
import pytest

from ecg_ptbxl.baseline import CLASSES
from ecg_ptbxl.signal_comparison import (
    SIGNAL_METRICS,
    combine_signal_measurements,
    median_group_differences,
    summarize_signal_groups,
)


def measurements():
    labels = pd.DataFrame({"ecg_id": [9, 2, 7], "patient_id": [100, 100, 200]})
    for label in CLASSES:
        labels[label] = [1, 1, 0]
    keys = pd.DataFrame({"ecg_id": [2, 7, 9] * 2, "lead": ["II"] * 3 + ["V1"] * 3})
    tables = {
        metric: keys.assign(**{metric: np.array([3, 10, 1, 6, 20, 2], dtype=float)})
        for metric in SIGNAL_METRICS
    }
    return tables, labels


def test_aligns_by_id_and_lead_and_keeps_multiple_labels():
    tables, labels = measurements()
    tables["range_mV"] = tables["range_mV"].sample(frac=1, random_state=8)
    result = combine_signal_measurements(tables, labels)
    assert len(result) == 6
    assert result.loc[result.ecg_id.eq(9), list(CLASSES)].eq(1).all().all()
    summary = summarize_signal_groups(result)
    group = summary.query("`class` == 'MI' and value == 1 and lead == 'II'").iloc[0]
    assert group.n_records == 2
    assert group.n_patients == 1
    assert group["median"] == 2
    assert group.q25 == 1.5 and group.q75 == 2.5
    delta = median_group_differences(summary)
    row = delta.query("`class` == 'MI' and lead == 'II' and metric == 'range_mV'").iloc[0]
    assert row.difference_1_minus_0 == -8


@pytest.mark.parametrize("problem", ["duplicate", "missing", "nonfinite"])
def test_rejects_misaligned_or_invalid_measurements(problem):
    tables, labels = measurements()
    if problem == "duplicate":
        tables["range_mV"] = pd.concat([tables["range_mV"], tables["range_mV"].iloc[:1]])
    elif problem == "missing":
        tables["range_mV"] = tables["range_mV"].iloc[1:]
    else:
        tables["range_mV"].loc[0, "range_mV"] = np.inf
    with pytest.raises(ValueError):
        combine_signal_measurements(tables, labels)
