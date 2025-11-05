from ultralytics import YOLO
import os

# ✅ Path to your dataset YAML file
DATA_YAML = r"C:\ParkNear\camera_integration\data\parking_area\data.yaml"

# ✅ Change directory to where your YOLO files are located
os.chdir(r"C:\ParkNear\camera_integration\data\parking_area")

# ✅ Load YOLOv11n model (you can use yolo11s.pt if you have a better GPU)
model = YOLO("yolo11n.pt")

# ✅ Train model
model.train(
    data=DATA_YAML,           # your data.yaml path
    epochs=50,                # increase for better accuracy
    imgsz=640,                # image size (default 640)
    batch=8,                  # adjust based on memory
    name="parkingslot_train_v1",  # name of run folder
    project="runs/detect",    # results will go to runs/detect/
    patience=10,              # early stop if no improvement
    device="0" if os.name != "nt" else "cpu"  # use GPU if available
)

# ✅ Evaluate trained model
metrics = model.val()
print("✅ Evaluation metrics:", metrics)
