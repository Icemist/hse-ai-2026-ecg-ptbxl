"""Compare training augmentations on the checkpoint 3 CNN with one shared seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from ecg_ptbxl.baseline import CLASSES, LEADS, calculate_metrics, prepare_records  # noqa: E402
from ecg_ptbxl.cnn import (  # noqa: E402
    ECGNet,
    TrainConfig,
    macro_metrics,
    make_arrays,
    predict_array,
    train_model,
)
from ecg_ptbxl.training_augmentations import PARAMETERS  # noqa: E402

MODES = ("none", "noise", "gain", "wander", "shift", "all")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def data_directory(root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        candidates = [explicit, explicit / "1.0.3"]
    else:
        candidates = [
            root / "data/raw/ptb-xl/1.0.3",
            root / "data/raw/ptb-xl",
            root / "data/ptb-xl/1.0.3",
            root / "data/ptb-xl",
            root / "data",
        ]
    for candidate in candidates:
        if (candidate / "ptbxl_database.csv").is_file():
            return candidate.resolve()
    raise FileNotFoundError("PTB-XL not found; pass --data-dir with ptbxl_database.csv")


def prepare_arrays(root: Path, data_dir: Path):
    records = prepare_records(data_dir)
    cache = root / "data/processed/augmentation_cnn_signals.npy"
    cache.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "ecg_ids": records.ecg_id.astype(int).tolist(),
        "metadata_sha256": sha256(data_dir / "ptbxl_database.csv"),
        "scp_sha256": sha256(data_dir / "scp_statements.csv"),
        "leads": list(LEADS),
    }
    sidecar = cache.with_suffix(".json")
    if cache.exists():
        if not sidecar.exists() or json.loads(sidecar.read_text(encoding="utf-8")) != metadata:
            raise ValueError(f"Cache IDs or source metadata changed: {cache}")
    X, y, split, scaler = make_arrays(records, data_dir, cache=cache)
    if not np.isfinite(X).all() or not all(np.isfinite(v).all() for v in scaler.values()):
        raise ValueError("Non-finite training data or normalization statistics")
    if (scaler["std"] <= 0).any():
        raise ValueError("Non-positive normalization scale")
    write_json(sidecar, metadata)
    return records, X, y, split, scaler, metadata


def run_one(
    mode,
    seed,
    config,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    scaler,
    records,
    split,
    artifacts,
    experiment,
    device,
):
    folder = artifacts / mode
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(
        json.dumps({"experiment": experiment, "mode": mode}, sort_keys=True).encode()
    ).hexdigest()
    result_path = folder / "result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if previous["fingerprint"] != fingerprint:
            raise ValueError(f"Settings changed for {mode}; use a fresh --artifacts directory")
        for name, checksum in previous["artifact_sha256"].items():
            if not (folder / name).is_file() or sha256(folder / name) != checksum:
                raise ValueError(f"Missing or altered completed artifact: {folder / name}")
        print(f"Reusing completed run: {mode}", flush=True)
        return previous

    def progress(row):
        print(json.dumps({"mode": mode, "seed": seed, **row}), flush=True)

    print(f"Starting {mode}, seed={seed}, device={device}", flush=True)
    started = time.monotonic()
    model, history, best_epoch = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        config,
        seed=seed,
        device=device,
        augmentation=mode,
        scaler=scaler,
        epoch_callback=progress,
    )
    history.to_csv(folder / "history.csv", index=False)
    predictions = {
        "val": predict_array(model, X_val),
        "test": predict_array(model, X_test),
    }
    metrics = {}
    for name, targets in (("val", y_val), ("test", y_test)):
        probabilities = predictions[name]
        metrics[name] = macro_metrics(targets, probabilities)
        output = records.loc[split == name, ["ecg_id", "patient_id", *CLASSES]].copy()
        for index, label in enumerate(CLASSES):
            output[f"p_{label}"] = probabilities[:, index]
        output.to_csv(folder / f"predictions_{name}.csv", index=False)
        calculate_metrics(targets, probabilities).to_csv(folder / f"metrics_{name}.csv")

    checkpoint = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scaler": {k: torch.from_numpy(v.copy()) for k, v in scaler.items()},
        "classes": list(CLASSES),
        "leads": list(LEADS),
        "threshold": 0.5,
        "seed": seed,
        "mode": mode,
        "best_epoch": int(best_epoch),
        "config": asdict(config),
        "parameters": PARAMETERS,
        "fingerprint": fingerprint,
    }
    checkpoint_path = folder / "model.pt"
    torch.save(checkpoint, checkpoint_path)
    restored = ECGNet().to(device)
    restored.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)["state_dict"]
    )
    np.testing.assert_allclose(
        predict_array(restored, X_val),
        predictions["val"],
        rtol=1e-5,
        atol=1e-6,
    )
    result = {
        "mode": mode,
        "seed": seed,
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "elapsed_seconds": time.monotonic() - started,
        "metrics": metrics,
        "fingerprint": fingerprint,
        "artifact_sha256": {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()},
    }
    write_json(result_path, result)
    print(json.dumps({"completed": mode, "metrics": metrics}), flush=True)
    return result


def report(results, artifacts: Path, output: Path, experiment: dict) -> None:
    rows, histories, per_class, predictions = [], [], [], []
    for result in results:
        mode = result["mode"]
        row = {key: result[key] for key in ("mode", "seed", "best_epoch", "epochs_run")}
        row["elapsed_seconds"] = result["elapsed_seconds"]
        for split in ("val", "test"):
            for name, value in result["metrics"][split].items():
                row[f"{split}_{'roc_auc' if name == 'ROC-AUC' else name.lower()}"] = value
            table = pd.read_csv(artifacts / mode / f"metrics_{split}.csv")
            table.insert(0, "split", split)
            table.insert(0, "mode", mode)
            per_class.append(table)
            probabilities = pd.read_csv(artifacts / mode / f"predictions_{split}.csv")
            probabilities.insert(0, "split", split)
            probabilities.insert(0, "mode", mode)
            predictions.append(probabilities)
        rows.append(row)
        histories.append(pd.read_csv(artifacts / mode / "history.csv").assign(mode=mode))
    summary = pd.DataFrame(rows)
    reference = summary.loc[summary["mode"].eq("none")].iloc[0]
    for split in ("val", "test"):
        summary[f"delta_{split}_roc_auc"] = (
            summary[f"{split}_roc_auc"] - reference[f"{split}_roc_auc"]
        )
    summary.to_csv(output / "summary.csv", index=False)
    pd.concat(per_class, ignore_index=True).to_csv(output / "per_class.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(output / "history.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    write_json(output / "experiment.json", experiment)
    print(summary.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "reports/checkpoint3/augmentations"
    artifacts = args.artifacts or root / "models/checkpoint3/augmentations"
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    config = TrainConfig()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = data_directory(root, args.data_dir)
    records, X, y, split, scaler, cache_metadata = prepare_arrays(root, data_dir)
    manifest = records[["ecg_id", "patient_id", "strat_fold", "split", *CLASSES]].copy()
    manifest.to_csv(output / "split_manifest.csv", index=False)
    experiment = {
        "base_branch": "UlyShel/1d-cnn",
        "base_commit": "1d86ccb243c39cc5e5b1572b576f002b7ee7d623",
        "seed": args.seed,
        "modes": list(MODES),
        "config": asdict(config),
        "parameters": PARAMETERS,
        "augmentation_probability": 0.5,
        "selection_metric": "val macro ROC-AUC",
        "threshold": 0.5,
        "classes": list(CLASSES),
        "leads": list(LEADS),
        "records": len(records),
        "split_sizes": records.split.value_counts().to_dict(),
        "normalization": {key: values.tolist() for key, values in scaler.items()},
        "dataset_metadata_sha256": cache_metadata["metadata_sha256"],
        "scp_sha256": cache_metadata["scp_sha256"],
        "split_manifest_sha256": sha256(output / "split_manifest.csv"),
        "source_sha256": {
            name: sha256(root / "src/ecg_ptbxl" / name)
            for name in ("cnn.py", "training_augmentations.py", "augmentations.py", "baseline.py")
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "threads": args.threads,
            "deterministic_algorithms": True,
            "allow_tf32": False,
        },
    }
    arrays = {name: (X[split == name], y[split == name]) for name in ("train", "val", "test")}
    del X
    results = []
    for mode in MODES:
        results.append(
            run_one(
                mode,
                args.seed,
                config,
                *arrays["train"],
                *arrays["val"],
                *arrays["test"],
                scaler,
                records,
                split,
                artifacts,
                experiment,
                device,
            )
        )
        if device == "cuda":
            torch.cuda.empty_cache()
    report(results, artifacts, output, experiment)


if __name__ == "__main__":
    main()
