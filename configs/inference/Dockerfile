# ЛР5: CPU-образ для пакетного інференсу YOLO11n
# Збірка з кореня проєкту:
#   docker build -f configs/inference/Dockerfile -t yolo-inference:1.0 .
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# System libraries for OpenCV
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch (окремо, щоб не тягнути CUDA-збірку)
RUN python -m pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install inference dependencies
COPY configs/inference/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt

# Copy Python inference script (останнім — щоб зміни коду не скидали кеш залежностей)
COPY scripts/inference_docker.py /app/inference.py

# Create non-root user
RUN useradd --create-home --uid 10001 appuser && \
    mkdir -p /app/models /app/input /app/output && \
    chown -R appuser:appuser /app/output
USER appuser

ENTRYPOINT ["python", "/app/inference.py"]
CMD ["--model", "/app/models/best.pt", "--source", "/app/input", "--output", "/app/output"]
