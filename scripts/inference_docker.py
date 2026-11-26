"""ЛР5: пакетний інференс (Batch Inference) навченої YOLO11n — для запуску в Docker.

Локальна перевірка без Docker:
    python scripts/inference_docker.py --model artifacts/lab03/model/best.pt \
        --source data/inference/input --output data/inference/output/local --imgsz 416 --device cpu

У контейнері (yolo-inference:1.0) шляхи за замовчуванням: /app/models/best.pt, /app/input, /app/output.
"""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
import json
import os
import platform

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = ArgumentParser(description="YOLO Batch Inference in Docker")
    parser.add_argument("--model", default="/app/models/best.pt", help="Path to trained YOLO model")
    parser.add_argument("--source", default="/app/input", help="Input image or directory")
    parser.add_argument("--output", default="/app/output", help="Directory for inference results")
    parser.add_argument("--imgsz", type=int, default=416, help="Target input image size")
    parser.add_argument("--device", default="cpu", help="cpu or GPU index")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    return parser.parse_args()


def validate_inputs(model_path: Path, source: Path) -> list[Path]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if source.is_file():
        images = [source] if source.suffix.lower() in IMAGE_EXTENSIONS else []
    elif source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        raise FileNotFoundError(f"Source not found: {source}")
    if not images:
        raise ValueError(f"No supported images found in: {source}")
    return images


def main():
    args = parse_args()
    model_path, source, output = Path(args.model), Path(args.source), Path(args.output)
    images = validate_inputs(model_path, source)
    output.mkdir(parents=True, exist_ok=True)

    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version

    t0 = perf_counter()
    model = YOLO(str(model_path))
    model_load_seconds = perf_counter() - t0

    t1 = perf_counter()
    results = model.predict(
        source=[str(p) for p in images],
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        save=True,
        project=str(output.parent.resolve()),  # абсолютний шлях: інакше Ultralytics 8.4 кладе project у runs/detect/
        name=output.name,
        exist_ok=True,
        verbose=False,
    )
    inference_seconds = perf_counter() - t1

    counter = Counter()
    per_image = []
    speeds = {"preprocess": [], "inference": [], "postprocess": []}
    for r in results:
        names = [r.names[int(c)] for c in r.boxes.cls.tolist()]
        counter.update(names)
        per_image.append({"image": Path(r.path).name, "detections": len(names),
                          "classes": dict(Counter(names))})
        for key in speeds:
            speeds[key].append(r.speed.get(key, 0.0))

    def avg(values):
        return round(sum(values) / len(values), 2) if values else 0.0

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(model_path),
        "source": str(source),
        "imgsz": args.imgsz,
        "device": args.device,
        "conf": args.conf,
        "images_processed": len(results),
        "total_detections": sum(counter.values()),
        "detections_by_class": dict(counter.most_common()),
        "model_load_seconds": round(model_load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "throughput_images_per_second": round(len(results) / inference_seconds, 3),
        "average_preprocess_ms": avg(speeds["preprocess"]),
        "average_model_inference_ms": avg(speeds["inference"]),
        "average_postprocess_ms": avg(speeds["postprocess"]),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics_version,
            "cpu_count_visible": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "per_image": per_image,
    }
    (output / "inference_summary.json").write_text(json.dumps(summary, indent=4, ensure_ascii=False))

    print(f"Model: {model_path}")
    print(f"Image size: {args.imgsz}")
    print(f"Images processed: {summary['images_processed']}")
    print(f"Total detections: {summary['total_detections']}")
    print(f"Model load: {summary['model_load_seconds']} s")
    print(f"Inference time: {summary['inference_seconds']} s")
    print(f"Throughput: {summary['throughput_images_per_second']} images/s")
    print(f"Avg model inference: {summary['average_model_inference_ms']} ms/image")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
