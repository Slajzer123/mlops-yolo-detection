# MLOps YOLO Object Detection Project

Навчальний MLOps-проєкт (ЛР1–ЛР5): виявлення працівників і засобів індивідуального
захисту (каски, жилети, рукавиці, взуття, окуляри) на будівельному майданчику моделлю
**YOLO11n**, навченою на датасеті **Construction-PPE**.

```
дані (DVC) → навчання (скрипти) → метрики/артефакти (DVC) → експерименти (MLflow) → інференс (Docker)
```

## Інструменти
Ubuntu (WSL2 / Ubuntu Server) · Python venv · Git/GitHub · DVC · Ultralytics YOLO11 ·
Jupyter Notebook · MLflow · Docker / Docker Compose

## Структура проєкту
```
mlops-yolo-detection/
├── configs/
│   ├── construction-ppe.yaml            # ЛР2: конфіг повного датасету
│   ├── construction-ppe-small.yaml      # ЛР2: конфіг малого датасету
│   ├── mlflow/compose.yaml              # ЛР4: MLflow Tracking Server у Docker
│   └── inference/                       # ЛР5: Dockerfile, compose.yaml, requirements.txt
├── datasets/
│   ├── construction-ppe/                # повний датасет (не в Git, не в DVC)
│   └── construction-ppe-small.dvc       # ЛР2: малий датасет під DVC
├── artifacts/lab03/*.dvc                # ЛР3: модель, метрики, графіки, прогнози, метадані під DVC
├── notebooks/
│   ├── 01_smoke_test_yolo.ipynb         # ЛР1
│   ├── 02_dataset_preview.ipynb         # ЛР2
│   ├── lab03_yolo_training.ipynb        # ЛР3
│   └── lab04_mlflow.ipynb               # ЛР4 (частина 1)
├── scripts/
│   ├── create_construction_ppe_subset.py  # ЛР2
│   ├── train_yolo.py                      # ЛР3 + ЛР4 (MLflow)
│   ├── analyze_metrics.py                 # ЛР3
│   ├── predict_yolo.py                    # ЛР3
│   ├── prepare_artifacts.py               # ЛР3
│   ├── register_best_model.py             # ЛР4: Model Registry
│   ├── inference_docker.py                # ЛР5
│   └── run_lab05_experiments.sh           # ЛР5: експерименти A–D
├── src/predict.py                       # ЛР1: smoke test
├── reports/                             # логи та результати по лабах
├── data/  models/  runs/  tests/  docker/
├── requirements.txt  .env.example  .gitignore  .dockerignore
└── docs/WSL_GUIDE.md                    # покрокова інструкція відтворення
```

## Швидкий старт
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
dvc pull                       # датасет construction-ppe-small та артефакти ЛР3
```

## Основні команди
```bash
# ЛР1 smoke test
python src/predict.py

# ЛР2 малий датасет (потрібен повний датасет у datasets/construction-ppe)
python scripts/create_construction_ppe_subset.py --overwrite

# ЛР3 навчання → аналіз → прогноз → артефакти
python scripts/train_yolo.py --epochs 20 --imgsz 416 --batch 8 --name yolo11n_construction_ppe_small --no-mlflow
python scripts/analyze_metrics.py --results runs/detect/lab03_script/yolo11n_construction_ppe_small/results.csv
python scripts/predict_yolo.py --model runs/detect/lab03_script/yolo11n_construction_ppe_small/weights/best.pt
python scripts/prepare_artifacts.py --run-dir runs/detect/lab03_script/yolo11n_construction_ppe_small \
       --prediction-dir runs/detect/lab03_prediction/predictions_best_model

# ЛР4 MLflow
docker compose -f configs/mlflow/compose.yaml up -d
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python scripts/train_yolo.py --epochs 20 --imgsz 416 --batch 8 --name yolo11n_mlflow_exp01
python scripts/register_best_model.py --stage Production

# ЛР5 Docker-інференс
docker build -f configs/inference/Dockerfile -t yolo-inference:1.0 .
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose -f configs/inference/compose.yaml run --rm yolo-inference
./scripts/run_lab05_experiments.sh
```

## Примітка щодо датасету
Актуальна версія архіву Construction-PPE (Ultralytics assets) містить 12 класів
(`helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots,
forklift, no_vest`) та лише підмножини `train` (800) і `val` (200). Тому скрипт
`create_construction_ppe_subset.py` формує `test` з тих зображень `val`, які не потрапили у
val-subset (вибірки не перетинаються).
