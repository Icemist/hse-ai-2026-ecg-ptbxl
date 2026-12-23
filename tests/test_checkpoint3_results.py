import numpy as np
import pandas as pd
import pytest

from ecg_ptbxl.baseline import CLASSES
from ecg_ptbxl.checkpoint3_results import load_error_results, prediction_frame


def example_predictions():
    targets = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]])
    records = pd.DataFrame(targets, columns=CLASSES, index=[77, 12])
    records["ecg_id"] = [901, 222]
    records["patient_id"] = [55, 66]
    probabilities = targets * 0.8 + 0.1
    return records, targets, probabilities


def test_prediction_export_preserves_record_order():
    records, targets, probabilities = example_predictions()
    frame = prediction_frame(records, targets, probabilities)
    assert frame.ecg_id.tolist() == [901, 222]
    assert frame.patient_id.tolist() == [55, 66]
    np.testing.assert_array_equal(frame.filter(like="true_").to_numpy(), targets)
    np.testing.assert_array_equal(frame.filter(like="prob_").to_numpy(), probabilities)
    with pytest.raises(ValueError, match="order"):
        prediction_frame(records.iloc[::-1], targets, probabilities)


def test_fresh_error_results_use_complete_export(tmp_path):
    records, targets, probabilities = example_predictions()
    directory = tmp_path / "outputs/cnn"
    directory.mkdir(parents=True)
    prediction_frame(records, targets, probabilities).to_csv(
        directory / "predictions_test_seed42.csv", index=False
    )
    errors, metrics, worst = load_error_results(tmp_path, fresh=True)
    assert len(errors) == len(metrics) == 5
    assert (errors[["TN", "FP", "FN", "TP"]].sum(axis=1) == 2).all()
    np.testing.assert_array_equal(metrics[["roc_auc", "ap", "f1"]].to_numpy(), 1)
    assert worst.empty


def test_saved_error_view_does_not_require_predictions(tmp_path):
    directory = tmp_path / "reports/checkpoint3/final"
    directory.mkdir(parents=True)
    for filename in ("error_confusion.csv", "error_metrics.csv", "worst_errors.csv"):
        pd.DataFrame({"class": ["MI"]}).to_csv(directory / filename, index=False)
    tables = load_error_results(tmp_path)
    assert all(table["class"].tolist() == ["MI"] for table in tables)
