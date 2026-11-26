"""ЛР3: прогнозування навченою YOLO-моделлю.

    python scripts/predict_yolo.py \
        --model runs/detect/lab03_script/yolo11n_construction_ppe_small/weights/best.pt \
        --source datasets/construction-ppe-small/images/test \
        --conf 0.25 --project lab03_prediction --name predictions_best_model
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from ultralytics import YOLO


def parse_args():
    parser = ArgumentParser(description="Run prediction with trained YOLO model")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model weights")
    parser.add_argument("--source", type=str, default="datasets/construction-ppe-small/images/test",
                        help="Image, directory or URL")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image size")
    parser.add_argument("--project", type=str, default="lab03_prediction", help="Output project dir")
    parser.add_argument("--name", type=str, default="predictions_best_model", help="Output run name")
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.model).exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    model = YOLO(args.model)
    results = model.predict(source=args.source, conf=args.conf, imgsz=args.imgsz, save=True,
                            project=args.project, name=args.name, exist_ok=True, verbose=False)
    counter = Counter()
    for r in results:
        for cls_id in r.boxes.cls.tolist():
            counter[r.names[int(cls_id)]] += 1
    save_dir = Path(results[0].save_dir) if results else Path(args.project) / args.name
    summary = {"model": args.model, "source": args.source, "conf": args.conf,
               "images": len(results), "detections": sum(counter.values()),
               "detections_by_class": dict(counter.most_common())}
    (save_dir / "prediction_summary.json").write_text(json.dumps(summary, indent=4, ensure_ascii=False))
    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print(f"Predictions saved to: {save_dir}")


if __name__ == "__main__":
    main()
