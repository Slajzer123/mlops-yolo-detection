#!/usr/bin/env bash
# ЛР5: усі чотири експерименти продуктивності (A–D) одним запуском + зведена таблиця.
# Запускати з кореня проєкту після `docker build ... -t yolo-inference:1.0 .`
set -euo pipefail
MODEL="$(pwd)/artifacts/lab03/model/best.pt"
IN="$(pwd)/data/inference/input"
OUT="$(pwd)/data/inference/output"
mkdir -p "$OUT"

run() {  # $1=name $2=imgsz $3=extra docker args
  echo "=== Experiment $1 (imgsz=$2, limits: ${3:-none})"
  docker run --rm $3 --memory="4g" --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$MODEL:/app/models/best.pt:ro" -v "$IN:/app/input:ro" -v "$OUT:/app/output" \
    yolo-inference:1.0 --imgsz "$2" --device cpu --output "/app/output/$1"
}

run imgsz416 416 ""
run imgsz640 640 ""
run cpu1 416 "--cpus=1"
run cpu2 416 "--cpus=2"

python3 - "$OUT" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
rows = [("A", "imgsz416", 416, "без ліміту"), ("B", "imgsz640", 640, "без ліміту"),
        ("C", "cpu1", 416, "1 CPU"), ("D", "cpu2", 416, "2 CPU")]
print(f"\n{'Конф.':6}{'imgsz':>6}{'CPU limit':>12}{'Зобр.':>7}{'Детекцій':>10}{'Час, с':>9}{'img/s':>8}{'inf, мс':>9}")
for key, d, imgsz, lim in rows:
    s = json.loads((out / d / "inference_summary.json").read_text())
    print(f"{key:6}{imgsz:>6}{lim:>12}{s['images_processed']:>7}{s['total_detections']:>10}"
          f"{s['inference_seconds']:>9.2f}{s['throughput_images_per_second']:>8.2f}{s['average_model_inference_ms']:>9.1f}")
PY
