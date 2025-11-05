from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import tempfile
import os

app = Flask(__name__)

# Load your trained models (use relative paths inside the repo)
toy_car_model = YOLO("toycar_best.pt")
parking_slot_model = YOLO("parkingslot_best.pt")

def is_overlap(box1, box2):
    x1, y1, x2, y2 = box1
    xa1, ya1, xa2, ya2 = box2
    return not (x2 < xa1 or x1 > xa2 or y2 < ya1 or y1 > ya2)

@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image uploaded"}), 400

    # Save to a temp file
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    file.save(tmp.name)

    # Read image
    frame = cv2.imread(tmp.name)
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    # Detect parking slots
    parking_results = parking_slot_model(frame, conf=0.5, verbose=False)
    parking_boxes = []
    for result in parking_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            parking_boxes.append((x1, y1, x2, y2))
    parking_boxes.sort(key=lambda b: b[0])

    # Detect toy cars
    toy_results = toy_car_model(frame, conf=0.5, verbose=False)
    car_boxes = []
    for result in toy_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            car_boxes.append((x1, y1, x2, y2))

    # Match cars to slots
    parking_status = {}
    for i, pbox in enumerate(parking_boxes[:6], start=1):
        occupied = any(is_overlap(pbox, cbox) for cbox in car_boxes)
        parking_status[f"Slot_{i}"] = "Occupied" if occupied else "Available"

    os.remove(tmp.name)
    return jsonify(parking_status)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "YOLO detection API is running."})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
