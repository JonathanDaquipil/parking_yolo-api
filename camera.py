import cv2
from ultralytics import YOLO
import firebase_admin
from firebase_admin import firestore
from connect_firebase import init_firebase
import cloudinary
import cloudinary.uploader
import time

# ✅ Cloudinary configuration
cloudinary.config(
    cloud_name="dokqikw6o",
    api_key="877622288246486",
    api_secret="DkUfZ83BxZVmpS0LfWrtBZQnKg0"
)

# ✅ Initialize Firebase
db = init_firebase()
doc_ref = db.collection("parking_area").document("Robinson")

# ✅ Load YOLO models
toy_car_model = YOLO(r"C:\ParkNear\camera_integration\data\runs\detect\toycar_train_v113\weights\best.pt")
parking_slot_model = YOLO(r"C:\Users\User\Documents\test\test\runs\detect\parkingslot_train_v1\weights\best.pt")

# ✅ Start camera
url = "http://100.82.110.74:8080/?action=stream"

cap = cv2.VideoCapture(url)
if not cap.isOpened():
    print("❌ Camera not accessible.")
    exit()

last_upload_time = 0

def is_overlap(box1, box2):
    """Check if two boxes overlap."""
    x1, y1, x2, y2 = box1
    xa1, ya1, xa2, ya2 = box2
    return not (x2 < xa1 or x1 > xa2 or y2 < ya1 or y1 > ya2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ✅ Detect parking slots (only one class labeled 'Slot')
    parking_results = parking_slot_model(frame, conf=0.5, verbose=False)
    parking_boxes = []

    for result in parking_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            parking_boxes.append((x1, y1, x2, y2))

    # ✅ Sort slots left-to-right for consistent numbering
    parking_boxes.sort(key=lambda b: b[0])

    # ✅ Detect toy cars
    toy_results = toy_car_model(frame, conf=0.5, verbose=False)
    car_boxes = []
    for result in toy_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            car_boxes.append((x1, y1, x2, y2))
            label = result.names[int(box.cls[0])]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # ✅ Check parking slot occupancy
    parking_status = {}
    for i, pbox in enumerate(parking_boxes[:6], start=1):  # Limit to 6 slots
        occupied = any(is_overlap(pbox, cbox) for cbox in car_boxes)
        status = "Occupied" if occupied else "Available"

        # 🔴 Red if occupied, 🟢 Green if available
        color = (0, 0, 255) if occupied else (0, 255, 0)
        cv2.rectangle(frame, (pbox[0], pbox[1]), (pbox[2], pbox[3]), color, 2)
        cv2.putText(frame, f"Slot {i}: {status}", (pbox[0], max(pbox[1] - 5, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        parking_status[f"Slot_{i}"] = status

    # ✅ Update Firestore
    doc_ref.set(parking_status, merge=True)

    # ✅ Upload snapshot every 2 seconds
    current_time = time.time()
    if current_time - last_upload_time > 2:
        snapshot_path = "frame.jpg"
        cv2.imwrite(snapshot_path, frame)
        upload_result = cloudinary.uploader.upload(snapshot_path, folder="parking_cameras")
        image_url = upload_result.get("secure_url")
        print("📷 Uploaded snapshot:", image_url)

        # ✅ Save image URL to Firestore
        db.collection("camera").document("camera_1").set({
            "camera": "1",
            "name": "Prototype Parking Area",
            "url": image_url,
            "timestamp": firestore.SERVER_TIMESTAMP
        }, merge=True)

        last_upload_time = current_time

    # ✅ Display live feed
    frame = cv2.resize(frame, (900, 600))
    cv2.imshow("🚗 Smart Parking Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
