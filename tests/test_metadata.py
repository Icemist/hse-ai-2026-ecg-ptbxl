import numpy as np
import pandas as pd

from ecg_ptbxl.metadata import (
    CLASSES,
    metadata_pair_counts,
    metadata_pair_samples,
    metadata_quality,
    prepare_metadata,
    reviewed_measurements,
    reviewed_patient_records,
)


def test_review_preserves_raw_fields_labels_and_child_weight():
    source = pd.DataFrame(
        {
            "ecg_id": [6059, 6266, 4695, 10289, 99],
            "patient_id": [6064, 20132, 4798, 5336, 1],
            "age": [63, 60, 82, 2, 300],
            "height": [173, 66, 175, 85, 170],
            "weight": [5, np.nan, 17, 12, 70],
            "MI": [0, 1, 0, 1, 0],
        }
    )
    before = source.copy(deep=True)
    reviewed = prepare_metadata(source)
    pd.testing.assert_frame_equal(source, before)
    pd.testing.assert_frame_equal(reviewed[source.columns], before)
    assert reviewed.loc[:2, ["height_suspicious", "weight_suspicious"]].sum().sum() == 3
    assert reviewed.loc[3, "weight_clean"] == 12
    assert not reviewed.loc[3, "weight_suspicious"]
    assert reviewed.loc[4, "age_anonymized"] and pd.isna(reviewed.loc[4, "age_clean"])
    assert metadata_quality(reviewed).loc["weight", "отмечено_отдельно"] == 2


def test_reviewed_ids_are_not_blindly_applied_to_changed_patient_context():
    source = pd.DataFrame(
        {"ecg_id": [6059], "patient_id": [6064], "age": [2], "height": [85], "weight": [5]}
    )
    reviewed = prepare_metadata(source)
    assert reviewed.loc[0, "weight_clean"] == 5
    decisions = reviewed_measurements(reviewed)
    assert not decisions.loc[0, "совпадает_контекст"]
    assert "повторная проверка" in decisions.loc[0, "решение"]


def test_patient_context_includes_all_records_without_guessing_a_replacement():
    source = pd.DataFrame(
        {
            "ecg_id": [15351, 15514, 999],
            "patient_id": [12631] * 3,
            "age": [84] * 3,
            "height": [90, 90, 170],
            "weight": [np.nan] * 3,
        }
    )
    reviewed = prepare_metadata(source)
    assert reviewed.height_clean.isna().sum() == 2
    context = reviewed_patient_records(reviewed)
    assert context.ecg_id.tolist() == [999, 15351, 15514]
    assert context["ЭКГ_пациента"].eq(3).all()
    assert reviewed.loc[2, "height_clean"] == 170


def test_sampling_is_pairwise_reproducible_and_shared_by_label():
    source = pd.DataFrame(
        {
            "ecg_id": range(8),
            "patient_id": range(8),
            "age": [300, 50, 60, 70, 40, 30, 20, 10],
            "height": [170, np.nan, 180, 160, 165, 175, 140, 130],
            "weight": [70, 60, 80, 65, 75, 85, np.nan, 40],
        }
    )
    frame = prepare_metadata(source)
    for index, label in enumerate(CLASSES):
        frame[label] = (frame.ecg_id + index) % 2
    full = metadata_pair_samples(frame, max_points=100)
    assert 0 in set(full[("height_clean", "weight_clean")].ecg_id)
    assert 0 not in set(full[("age_clean", "weight_clean")].ecg_id)
    assert 1 in set(full[("age_clean", "weight_clean")].ecg_id)
    first = metadata_pair_samples(frame, max_points=3)
    again = metadata_pair_samples(frame, max_points=3)
    for pair in first:
        pd.testing.assert_frame_equal(first[pair], again[pair])
        assert len(first[pair]) == 3
    counts = metadata_pair_counts(frame, first)
    for _, row in counts.iterrows():
        assert row["0_показано"] + row["1_показано"] == row["показано"] == 3
        assert row["0_доступно"] + row["1_доступно"] == row["доступно"]
