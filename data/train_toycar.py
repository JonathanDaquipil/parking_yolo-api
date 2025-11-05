from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="C:/ParkNear/camera_integration/data/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device="cpu",  # or 0 if you have GPU
    name="toycar_train_v11"
)
