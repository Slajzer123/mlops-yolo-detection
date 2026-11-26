"""ЛР1: YOLO smoke test через Python-скрипт."""
from ultralytics import YOLO
from ultralytics.utils import ASSETS  # bus.jpg входить у пакет ultralytics

model = YOLO("yolo11n.pt")
results = model.predict(
    source=str(ASSETS / "bus.jpg"),  # або "https://ultralytics.com/images/bus.jpg"
    conf=0.25,
    save=True,
    project="smoke",
    name="smoke_predict",
    exist_ok=True,
)
print("Smoke test completed.")
print(f"Number of result objects: {len(results)}")
for box in results[0].boxes:
    cls_name = results[0].names[int(box.cls)]
    print(f"object: {cls_name}, confidence: {float(box.conf):.2f}, box: {[round(v) for v in box.xyxy[0].tolist()]}")
