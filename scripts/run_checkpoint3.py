"""Explicitly rerun checkpoint 3 training in notebook copies, preserving the originals."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CNN_EXPORT = """\
# Export predictions with patient and ECG IDs in the original test order.
test_records = records.iloc[index["test"]]
test_probabilities = RUNS["seed42"]["probabilities"]
assert test_probabilities.shape == Y_test.shape == (len(test_records), len(CLASSES))
np.testing.assert_array_equal(test_records[list(CLASSES)].to_numpy(), Y_test)
assert np.isfinite(test_probabilities).all()
predictions_cnn = test_records[["ecg_id", "patient_id"]].reset_index(drop=True).copy()
for i, label in enumerate(CLASSES):
    predictions_cnn[f"true_{label}"] = Y_test[:, i].astype(int)
    predictions_cnn[f"prob_{label}"] = test_probabilities[:, i]
predictions_cnn.to_csv(OUT / "predictions_test_seed42.csv", index=False)
print("Predictions with IDs:", OUT / "predictions_test_seed42.csv")
"""


def execute_copy(root: Path, destination: Path, name: str, kernel_dir: Path, timeout: int) -> None:
    import nbformat
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    class LocalKernelManager(KernelManager):
        def __init__(self, *args, **kwargs):
            kwargs["kernel_spec_manager"] = KernelSpecManager(kernel_dirs=[str(kernel_dir)])
            super().__init__(*args, **kwargs)

    original = root / "notebooks" / name
    notebook = nbformat.read(original, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    notebook.cells.insert(
        0,
        nbformat.v4.new_markdown_cell(
            "Копия для повторного расчёта. Исходный ноутбук не изменяется. "
            "Авторские Markdown-тексты перенесены из исходника и могут описывать прежние "
            "результаты; текущие значения находятся в заново выполненных ячейках и CSV."
        ),
    )
    if name == "ML_cnn.ipynb":
        notebook.cells.insert(
            1,
            nbformat.v4.new_code_cell(
                "import torch\n"
                "torch.set_num_threads(4)\n"
                "torch.backends.cudnn.benchmark = False\n"
                "torch.backends.cudnn.deterministic = True\n"
                "torch.backends.cudnn.allow_tf32 = False\n"
                "torch.backends.cuda.matmul.allow_tf32 = False\n"
                "torch.use_deterministic_algorithms(True)\n"
            ),
        )
        for cell in notebook.cells:
            if cell.cell_type == "code" and cell.source.startswith("BASELINE = {"):
                lines = cell.source.splitlines()
                lines[0] = (
                    'BASELINE = pd.read_csv(ROOT / "outputs/baseline/metrics_macro.csv")'
                    '.set_index("split").loc["test", ["ROC-AUC", "AP", "F1"]].to_dict()'
                )
                cell.source = "\n".join(lines)
        notebook.cells.append(nbformat.v4.new_code_cell(CNN_EXPORT))
    target = destination / name
    client = NotebookClient(
        notebook,
        timeout=timeout if timeout > 0 else None,
        kernel_name="ecg-checkpoint3",
        kernel_manager_class=LocalKernelManager,
        resources={"metadata": {"path": str(root)}},
        allow_errors=False,
    )
    print(f"Executing {name}; copy: {target}", flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--augmentations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the six augmentation modes after baseline, CNN and error analysis (default: yes)",
    )
    parser.add_argument("--timeout", type=int, default=0, help="Seconds per cell; 0 means no limit")
    args = parser.parse_args()
    root = args.root.resolve()
    names = ("ML_baseline.ipynb", "ML_cnn.ipynb", "ML_error_analysis.ipynb")
    required = [root / "notebooks" / name for name in names]
    required.append(root / "data/raw/ptb-xl/ptbxl_database.csv")
    if args.augmentations:
        required.append(root / "scripts/run_training_augmentations.py")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Missing inputs: " + ", ".join(missing))
    destination = root / "outputs/checkpoint3/reproduced"
    kernel_dir = destination / "kernels"
    specification = kernel_dir / "ecg-checkpoint3"
    specification.mkdir(parents=True, exist_ok=True)
    python_path = os.pathsep.join(filter(None, [str(root / "src"), os.environ.get("PYTHONPATH")]))
    (specification / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Checkpoint 3 (current Python)",
                "language": "python",
                "env": {
                    "PYTHONPATH": python_path,
                    "MPLBACKEND": "module://matplotlib_inline.backend_inline",
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for name in names:
        execute_copy(root, destination, name, kernel_dir, args.timeout)
    if args.augmentations:
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts/run_training_augmentations.py"),
                "--root",
                str(root),
                "--seed",
                "42",
            ],
            cwd=root,
            check=True,
        )
    print("Completed. Notebook copies:", destination)
    print("Models and CSV outputs use the paths defined in the original notebooks.")


if __name__ == "__main__":
    main()
