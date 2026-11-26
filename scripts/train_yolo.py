"""ЛР3 + ЛР4: автоматизоване навчання YOLO з (необов'язковим) логуванням у MLflow.

ЛР3 (без MLflow):
    python scripts/train_yolo.py --epochs 10 --imgsz 416 --batch 8 --device cpu \
        --name yolo11n_construction_ppe_small

ЛР4 (з MLflow Tracking Server):
    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
    python scripts/train_yolo.py --epochs 10 --imgsz 416 --batch 8 --name yolo11n_mlflow_exp01

Якщо змінна MLFLOW_TRACKING_URI задана (або передано --mlflow), параметри, теги,
метрики за епохами та артефакти автоматично реєструються в MLflow.
"""
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import json
import math
import os
import platform
import subprocess
import sys
import time

import pandas as pd
from ultralytics import YOLO, settings


def parse_args():
    parser = ArgumentParser(description="Automated YOLO training for Construction-PPE-small dataset")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO model or path to weights")
    parser.add_argument("--data", type=str, default="datasets/construction-ppe-small/data.yaml",
                        help="Path to dataset YAML configuration")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or GPU index, e.g. 0")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (0 is safest on CPU/WSL)")
    parser.add_argument("--project", type=str, default="lab03_script", help="Project name (results go to runs/detect/<project>/<name>)")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (timestamp if omitted)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    mlflow_group = parser.add_mutually_exclusive_group()
    mlflow_group.add_argument("--mlflow", dest="mlflow", action="store_true", default=None,
                              help="Force MLflow logging")
    mlflow_group.add_argument("--no-mlflow", dest="mlflow", action="store_false", help="Disable MLflow logging")
    parser.add_argument("--experiment", type=str, default="Construction-PPE-YOLO-Automated",
                        help="MLflow experiment name")
    return parser.parse_args()


def create_experiment_name(model_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{Path(model_name).stem}_construction_ppe_{timestamp}"


def save_run_metadata(run_dir: Path, args, duration_s: float) -> None:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "seed": args.seed,
        "training_duration_s": round(duration_s, 1),
        "git_commit": get_git_commit(),
        "run_dir": str(run_dir),
        "best_model_path": str(run_dir / "weights" / "best.pt"),
        "last_model_path": str(run_dir / "weights" / "last.pt"),
    }
    with (run_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)


# ---------------------------------------------------------------- git helpers
def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True)


def get_git_commit() -> str:
    r = _git("rev-parse", "HEAD")
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def get_git_dirty() -> str:
    r = _git("status", "--porcelain")
    return str(bool(r.stdout.strip())).lower() if r.returncode == 0 else "unknown"


def get_dataset_dvc_md5(data_yaml: Path) -> str:
    """Хеш версії датасету з .dvc-файлу (зв'язок Git + DVC + MLflow)."""
    dvc_file = data_yaml.parent.with_suffix(".dvc")
    if dvc_file.exists():
        for line in dvc_file.read_text().splitlines():
            if "md5:" in line:
                return line.split("md5:")[1].strip()
    return "unknown"


# ------------------------------------------------------------- MLflow helpers
METRIC_PREFIXES = {
    "precision": "metrics/precision",
    "recall": "metrics/recall",
    "mAP50": "metrics/mAP50(",
    "mAP50_95": "metrics/mAP50-95",
}


def log_yolo_metrics(mlflow, run_dir: Path) -> None:
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = df.columns.str.strip()
    columns = {}
    for name, prefix in METRIC_PREFIXES.items():
        matches = [c for c in df.columns if c.lower().startswith(prefix.lower())]
        if not matches:
            raise ValueError(f"Metric {name} not found in results.csv")
        columns[name] = matches[0]
    loss_columns = [c for c in df.columns if "loss" in c]

    for index, row in df.iterrows():
        epoch = int(row["epoch"]) if "epoch" in df.columns else index + 1
        for name, column in columns.items():
            value = float(row[column])
            if math.isfinite(value):
                mlflow.log_metric(name, value, step=epoch)
        for column in loss_columns:
            value = float(row[column])
            if math.isfinite(value):
                mlflow.log_metric(column.replace("/", "_"), value, step=epoch)

    best_idx = df[columns["mAP50_95"]].idxmax()
    best = df.loc[best_idx]
    mlflow.log_metric("best_mAP50_95", float(best[columns["mAP50_95"]]))
    mlflow.log_metric("best_mAP50", float(best[columns["mAP50"]]))
    mlflow.log_metric("best_precision", float(best[columns["precision"]]))
    mlflow.log_metric("best_recall", float(best[columns["recall"]]))
    mlflow.log_metric("best_epoch", int(best["epoch"]) if "epoch" in df.columns else int(best_idx) + 1)


def log_yolo_artifacts(mlflow, run_dir: Path) -> None:
    artifact_files = {
        "results.csv": "metrics",
        "results.png": "plots",
        "confusion_matrix.png": "plots",
        "confusion_matrix_normalized.png": "plots",
        "BoxPR_curve.png": "plots",
        "BoxF1_curve.png": "plots",
        "args.yaml": "metadata",
        "run_metadata.json": "metadata",
    }
    for filename, destination in artifact_files.items():
        path = run_dir / filename
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path=destination)
    for filename in ["best.pt", "last.pt"]:
        path = run_dir / "weights" / filename
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path="model")


# ----------------------------------------------------------------------- main
def train(args, data_path: Path) -> tuple[Path, float]:
    model = YOLO(args.model)
    started = time.perf_counter()
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        exist_ok=True,
    )
    duration = time.perf_counter() - started
    run_dir = Path(model.trainer.save_dir)
    save_run_metadata(run_dir, args, duration)
    return run_dir, duration


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {data_path}")
    if args.name is None:
        args.name = create_experiment_name(args.model)

    use_mlflow = args.mlflow if args.mlflow is not None else bool(os.environ.get("MLFLOW_TRACKING_URI"))

    # Вимикаємо вбудовану інтеграцію Ultralytics: логування реалізуємо самостійно
    settings.update({"mlflow": False})

    print("Starting YOLO training")
    for key in ("model", "data", "epochs", "imgsz", "batch", "device", "name"):
        print(f"  {key}: {getattr(args, key)}")
    print(f"  MLflow logging: {use_mlflow}")

    if not use_mlflow:
        run_dir, duration = train(args, data_path)
    else:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name=args.name) as run:
            mlflow.log_params({
                "model": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
                "batch": args.batch, "device": args.device, "patience": args.patience,
                "seed": args.seed, "data": args.data,
            })
            mlflow.set_tags({
                "dataset.name": "Construction-PPE-small",
                "dataset.dvc_md5": get_dataset_dvc_md5(data_path),
                "git.commit": get_git_commit(),
                "git.dirty": get_git_dirty(),
                "model.family": "YOLO11",
                "task": "object_detection",
                "environment": "python-script",
            })
            run_dir, duration = train(args, data_path)
            mlflow.log_metric("training_duration_s", round(duration, 1))
            log_yolo_metrics(mlflow, run_dir)
            log_yolo_artifacts(mlflow, run_dir)
            print("MLflow Run ID:", run.info.run_id)

    print()
    print("Training completed")
    print(f"Training duration: {duration:.1f} s")
    print(f"Results saved to: {run_dir}")
    print(f"Best model: {run_dir / 'weights' / 'best.pt'}")
    print(f"Last model: {run_dir / 'weights' / 'last.pt'}")


if __name__ == "__main__":
    main()
