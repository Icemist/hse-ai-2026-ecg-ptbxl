"""Export one real PTB-XL test ECG as a JSON request for POST /forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import wfdb

from ecg_ptbxl.baseline import LEADS, prepare_records

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/ptb-xl")
    parser.add_argument("--ecg-id", type=int, help="ECG ID from the test split")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/api_request.json")
    args = parser.parse_args()
    records = prepare_records(args.data_dir)
    candidates = records.loc[records["split"].eq("test")]
    if args.ecg_id is not None:
        candidates = candidates.loc[candidates["ecg_id"].eq(args.ecg_id)]
    if candidates.empty:
        parser.error("Requested ECG is absent from the test split")
    record = candidates.iloc[0]
    signal, metadata = wfdb.rdsamp(str(args.data_dir / record.filename_lr))
    names = [name.upper() for name in metadata["sig_name"]]
    signal = signal[:, [names.index(lead) for lead in LEADS]]
    if metadata["fs"] != 100 or signal.shape != (1000, 12) or not np.isfinite(signal).all():
        parser.error("Expected a finite 100 Hz signal with shape (1000, 12)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"signal": signal.tolist(), "sampling_rate": 100}, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"ecg_id={int(record.ecg_id)}, patient_id={int(record.patient_id)}, split=test")
    print(args.output)


if __name__ == "__main__":
    main()
