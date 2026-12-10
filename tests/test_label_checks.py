import pandas as pd

from ecg_ptbxl.label_checks import label_pair_tables, patient_split_audit


def test_conditional_tables_use_group_denominators_and_keep_all_zero_rows():
    frame = pd.DataFrame(
        {
            "NORM": [0, 0, 1, 1],
            "MI": [0, 1, 1, 1],
            "STTC": [0, 0, 0, 0],
            "CD": [0, 0, 0, 0],
            "HYP": [0, 0, 0, 0],
        }
    )
    table = label_pair_tables(frame)
    assert len(table) == 10
    row = table.loc[table.A.eq("NORM") & table.B.eq("MI")].iloc[0]
    assert row[["n00", "n01", "n10", "n11"]].sum() == 4
    assert row["P_B1_A0"] == 0.5
    assert row["P_B1_A1"] == 1
    assert row["разность_pp"] == 50


def test_patient_audit_detects_leakage_with_different_ecg_ids():
    splits = {
        "train": pd.DataFrame({"ecg_id": [1, 2], "patient_id": [101, 102]}),
        "validation": pd.DataFrame({"ecg_id": [3], "patient_id": [102]}),
        "test": pd.DataFrame({"ecg_id": [4], "patient_id": [103]}),
    }
    summary, intersections = patient_split_audit(splits)
    assert summary.loc["train", "пациенты"] == 2
    assert intersections.loc["train / validation", "общие_пациенты"] == 1
    assert intersections["общие_ЭКГ"].sum() == 0
