# Відтворення проєкту на WSL2 (Ubuntu 22.04) — покрокова шпаргалка

Проєкт уже зібраний: код, notebooks, DVC-метадані, git-історія по лабах, навчена модель і
результати. На своїй машині потрібно **розгорнути середовище, перевірити, що все запускається,
і зробити скріншоти** для звітів. Повторно навчати модель не обов'язково.

> 📸 — місце, де робиться скріншот для звіту.

---

## 0. Підготовка WSL (один раз)

У PowerShell (Windows):
```powershell
wsl --version          # має бути WSL 2
wsl -l -v              # Ubuntu-22.04 ... VERSION 2
```
Рекомендовано дати WSL більше пам'яті: файл `C:\Users\<ім'я>\.wslconfig`
```ini
[wsl2]
memory=6GB
processors=4
```
і перезапустити: `wsl --shutdown`.

Увімкнути systemd (потрібен для Docker і SSH-служби) — у WSL:
```bash
sudo tee /etc/wsl.conf > /dev/null <<'EOF'
[boot]
systemd=true
EOF
```
Потім у PowerShell `wsl --shutdown` і знову відкрити Ubuntu.

---

## ЛР1. Середовище

### 1.1 Системні пакети
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl wget unzip tree htop nano python3 python3-venv python3-pip openssh-server
```

### 1.2 SSH (замість окремого Ubuntu Server використовуємо SSH у WSL)
```bash
sudo systemctl enable --now ssh
systemctl status ssh --no-pager | head -5
```
З PowerShell (Windows):
```powershell
ssh <твій_логін_у_ubuntu>@localhost
```
📸 підключення по SSH (вивід `hostnamectl` / `lsb_release -a` після входу).

### 1.3 Розпакування проєкту
Архів `mlops-yolo-detection-final.zip` завантажити у Windows (`Downloads`). У WSL:
```bash
mkdir -p ~/projects && cd ~/projects
cp /mnt/c/Users/<ім'я_windows>/Downloads/mlops-yolo-detection-final.zip .
unzip mlops-yolo-detection-final.zip
ls            # mlops-yolo-detection  dvc-storage
cd mlops-yolo-detection
```
`dvc-storage/` — локальне DVC-сховище, воно має лежати **поруч** із проєктом
(у `.dvc/config` прописано `../dvc-storage/mlops-yolo-detection`).

### 1.4 Python-середовище
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ipykernel install --user --name mlops-yolo --display-name "Python (mlops-yolo)"
```
Якщо `yolo` падає з `Illegal instruction (core dumped)`:
```bash
pip uninstall -y polars && pip install "polars[rtcompat]"
```
📸 версії:
```bash
python3 --version; git --version; docker --version; dvc --version; yolo version
```
📸 `tree -L 2 -I '.venv'`

### 1.5 Git і GitHub
```bash
git config --global user.name "Підцерковний Павло"
git config --global user.email "<твій email з GitHub>"
# переписати автора всіх комітів на тебе:
git rebase -r --root --exec "git commit --amend --no-edit --reset-author"
git log --oneline          # історія комітів по лабах
```
На GitHub створити **порожній** репозиторій `mlops-yolo-detection` (без README), далі:
```bash
git remote add origin git@github.com:<login>/mlops-yolo-detection.git   # або https://...
git push -u origin main
```
(для SSH-доступу: `ssh-keygen -t ed25519`, вміст `~/.ssh/id_ed25519.pub` додати в GitHub → Settings → SSH keys)

### 1.6 Jupyter через SSH-тунель
У WSL:
```bash
jupyter notebook --no-browser --ip=127.0.0.1 --port=8888
```
У PowerShell (друге вікно):
```powershell
ssh -L 8889:127.0.0.1:8888 <логін>@localhost
```
Відкрити у браузері `http://localhost:8889` (токен — з виводу jupyter).
Порт 8889 тут, щоб було видно, що трафік іде саме через тунель.
📸 Jupyter у браузері, 📸 вибраний kernel **Python (mlops-yolo)**, відкрити й запустити
`notebooks/01_smoke_test_yolo.ipynb`.

### 1.7 Smoke tests
```bash
yolo detect predict model=yolo11n.pt source='https://ultralytics.com/images/bus.jpg' conf=0.25
python src/predict.py
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=1 imgsz=320 batch=2
```
📸 / лог кожної команди.

### 1.8 Docker Engine
```bash
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
```
Закрити термінал, у PowerShell `wsl --shutdown`, відкрити знову.
```bash
docker run hello-world
docker run --rm python:3.11-slim python --version
```
📸 обидва виводи.
*(Альтернатива: Docker Desktop for Windows з увімкненою WSL Integration — тоді цей пункт не потрібен.)*

---

## ЛР2. Датасет і DVC
```bash
cd ~/projects/mlops-yolo-detection && source .venv/bin/activate
dvc pull                       # отримати construction-ppe-small і артефакти ЛР3 з dvc-storage
dvc status
cat datasets/construction-ppe-small.dvc
```
Повний датасет (≈650 МБ) — для демонстрації скрипта subset:
```bash
cd datasets && mkdir -p construction-ppe && cd construction-ppe
wget -O construction-ppe.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
unzip -q construction-ppe.zip && rm construction-ppe.zip
mv construction-ppe/* . && rmdir construction-ppe
sed -i 's#^path: .*#path: datasets/construction-ppe#' data.yaml
cd ../..
find datasets/construction-ppe -maxdepth 2 -type d | sort
for s in train val; do echo $s $(ls datasets/construction-ppe/images/$s | wc -l) $(ls datasets/construction-ppe/labels/$s | wc -l); done
```
📸 структура і кількості.

Перевірка скрипта subset (без перезапису DVC-версії — у тимчасову папку):
```bash
python scripts/create_construction_ppe_subset.py --target /tmp/ppe-small-check
for s in train val test; do echo $s $(ls /tmp/ppe-small-check/images/$s | wc -l) $(ls /tmp/ppe-small-check/labels/$s | wc -l); done
```
📸 вивід скрипта. Також: 📸 `notebooks/02_dataset_preview.ipynb` (bounding boxes, розподіл класів),
📸 `git log --oneline` (коміти з DVC), 📸 сторінка репозиторію на GitHub (є `.dvc`-файли, нема картинок).

---

## ЛР3. Навчання та артефакти
Результати вже є (`artifacts/lab03` після `dvc pull`). Для скріншотів достатньо показати:
```bash
cat artifacts/lab03/metrics/metrics_summary.json
cat artifacts/lab03/metadata/run_metadata.json
ls artifacts/lab03/*
dvc status
```
Коротка демонстрація того, що навчання запускається (2 епохи, ~1–2 хв):
```bash
python scripts/train_yolo.py --epochs 2 --imgsz 416 --batch 8 --name demo_run --no-mlflow
python scripts/analyze_metrics.py --results runs/detect/lab03_script/demo_run/results.csv --output-dir /tmp/demo_metrics
```
📸 запуск, 📸 `notebooks/lab03_yolo_training.ipynb` (уже з виводами — можна просто відкрити),
📸 графіки з `artifacts/lab03/plots/` і `artifacts/lab03/metrics/`.

---

## ЛР4. MLflow

### Частина 1 — локально з Jupyter
Відкрити `notebooks/lab04_mlflow.ipynb` і виконати всі комірки (використовує результати
`runs/detect/lab03_notebook/...`, вони є в архіві). Notebook сам створить `data/mlflow-local/`.
```bash
mlflow ui --backend-store-uri sqlite:///data/mlflow-local/mlflow.db --host 127.0.0.1 --port 5000
```
📸 MLflow UI: експеримент **Construction-PPE-YOLO-Notebook**, run, метрики, теги, артефакти.
Зупинити `Ctrl+C`.

### Частина 2 — Tracking Server у Docker
```bash
mkdir -p data/mlflow-server
docker compose -f configs/mlflow/compose.yaml up -d
docker compose -f configs/mlflow/compose.yaml ps
curl -f http://127.0.0.1:5000/health
```
📸. **В архіві `data/mlflow-server/` вже містить обидва мої експерименти (exp01, exp02) і
зареєстровану модель** — після `up -d` вони одразу видно в UI, повторне навчання не обов'язкове.
Якщо хочеш показати запуск наживо (на CPU ~7 і ~16 хв), дай інші імена, щоб не плутати:
```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python scripts/train_yolo.py --epochs 20 --imgsz 416 --batch 8 --name yolo11n_mlflow_exp03
python scripts/register_best_model.py --stage Production   # перереєструє найкращий run
# для демо на захисті вистачить: --epochs 2 --name demo_live
```
📸 MLflow UI: список run, порівняння (Compare) двох run, графіки mAP, артефакти (best.pt),
📸 Models → construction-ppe-yolo11n (alias `production`).
Перевірка збереження даних:
```bash
docker compose -f configs/mlflow/compose.yaml down
ls data/mlflow-server/
docker compose -f configs/mlflow/compose.yaml up -d   # експерименти на місці
```
📸 Таблицю порівняння для звіту заповнюй цифрами з UI (у звіті вже стоять мої значення —
якщо твої відрізнятимуться, заміни).

---

## ЛР5. Docker-інференс
```bash
mkdir -p data/inference/input data/inference/output
cp $(ls datasets/construction-ppe-small/images/test/*.jpg | head -8) data/inference/input/
ls -lh artifacts/lab03/model/best.pt && sha256sum artifacts/lab03/model/best.pt

# перевірка без Docker
python scripts/inference_docker.py --model artifacts/lab03/model/best.pt \
  --source data/inference/input --output data/inference/output/local --imgsz 416 --device cpu

# збірка образу (перший раз ~5–10 хв)
docker build -f configs/inference/Dockerfile -t yolo-inference:1.0 .
docker image ls yolo-inference
docker run --rm --entrypoint python yolo-inference:1.0 -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__)"

# запуск через docker run
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$(pwd)/artifacts/lab03/model/best.pt:/app/models/best.pt:ro" \
  -v "$(pwd)/data/inference/input:/app/input:ro" \
  -v "$(pwd)/data/inference/output:/app/output" \
  yolo-inference:1.0 --imgsz 416 --output /app/output/docker_run

# через Docker Compose
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose -f configs/inference/compose.yaml config
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose -f configs/inference/compose.yaml run --rm yolo-inference

# експерименти A–D одним скриптом + таблиця
./scripts/run_lab05_experiments.sh
```
Під час одного з запусків у другому терміналі: `docker stats` 📸.
📸 збірка, розмір образу, кожен запуск, таблиця, приклади картинок з
`data/inference/output/*/` (у Windows відкрий `\\wsl$\Ubuntu-22.04\home\<логін>\projects\...`).
**Цифри таблиці ЛР5 у звіті — підстав свої з виводу скрипта.**

---

## Захист — сценарій демонстрації (~5 хв)
1. `git log --oneline` + GitHub — історія по лабах, `.dvc`-файли замість даних.
2. `dvc status`, `cat datasets/construction-ppe-small.dvc` — версія даних.
3. `docker compose -f configs/mlflow/compose.yaml up -d` → MLflow UI: два експерименти, Compare, модель у Registry.
4. `./scripts/run_lab05_experiments.sh` (або один `docker compose ... run --rm yolo-inference`) →
   показати картинки з рамками і `inference_summary.json`.
