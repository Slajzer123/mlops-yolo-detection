"""ЛР3: збір артефактів навчання в artifacts/lab03 для подальшого версіонування через DVC.

    python scripts/prepare_artifacts.py \
        --run-dir runs/detect/lab03_script/yolo11n_construction_ppe_small \
        --prediction-dir runs/detect/lab03_prediction/predictions_best_model \
        --output-dir artifacts/lab03 --max-predictions 5
"""
from argparse import ArgumentParser
from pathlib import Path
import shutil


def parse_args():
    parser = ArgumentParser(description="Prepare YOLO training artifacts for DVC tracking")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to YOLO training run directory")
    parser.add_argument("--prediction-dir", type=str, required=True, help="Path to YOLO prediction results")
    parser.add_argument("--output-dir", type=str, default="artifacts/lab03", help="Prepared artifacts dir")
    parser.add_argument("--max-predictions", type=int, default=5, help="Max prediction images to copy")
    return parser.parse_args()


def copy_file(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied: {src} -> {dst}")
    else:
        print(f"Skipped missing file: {src}")


def copy_prediction_examples(prediction_dir: Path, output_dir: Path, max_predictions: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    images = sorted([*prediction_dir.glob("*.jpg"), *prediction_dir.glob("*.jpeg"), *prediction_dir.glob("*.png")])
    for image_path in images[:max_predictions]:
        copy_file(image_path, output_dir / image_path.name)
    copy_file(prediction_dir / "prediction_summary.json", output_dir / "prediction_summary.json")
    print(f"Copied {min(len(images), max_predictions)} prediction examples")


def main():
    args = parse_args()
    run_dir, prediction_dir, out = Path(args.run_dir), Path(args.prediction_dir), Path(args.output_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Training run directory not found: {run_dir}")
    if not prediction_dir.exists():
        raise FileNotFoundError(f"Prediction directory not found: {prediction_dir}")

    copy_file(run_dir / "weights" / "best.pt", out / "model" / "best.pt")
    copy_file(run_dir / "weights" / "last.pt", out / "model" / "last.pt")
    copy_file(run_dir / "results.csv", out / "metrics" / "results.csv")
    for plot in ["results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
                 "BoxPR_curve.png", "BoxF1_curve.png", "labels.jpg"]:
        copy_file(run_dir / plot, out / "plots" / plot)
    copy_file(run_dir / "args.yaml", out / "metadata" / "args.yaml")
    copy_file(run_dir / "run_metadata.json", out / "metadata" / "run_metadata.json")
    copy_prediction_examples(prediction_dir, out / "predictions", args.max_predictions)
    print(f"\nArtifact preparation completed\nArtifacts saved to: {out}")


if __name__ == "__main__":
    main()
