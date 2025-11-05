import cv2
import os
import time
import base64
from ultralytics import YOLO
import firebase_admin
from firebase_admin import firestore
from connect_firebase import init_firebase
import cloudinary
import cloudinary.uploader
from google import generativeai as genai

# =========================
# 🔧 CONFIGURATION SECTION
# =========================

# Cloudinary setup
cloudinary.config(
    cloud_name="dokqikw6o",
    api_key="877622288246486",
    api_secret="DkUfZ83BxZVmpS0LfWrtBZQnKg0"
)

# Gemini API setup
GEMINI_API_KEY = "AIzaSyBZ0EM-N9fbja0MPmjf6jezKa1VjBf8VZ0"
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("models/gemini-2.5-flash")

# Firebase setup
db = init_firebase()
doc_ref = db.collection("parking_area").document("Robinson")

# YOLO models
toy_car_model = YOLO(r"C:\ParkNear\toy_car\runs\detect\train\weights\best.pt")
parking_slot_model = YOLO(r"C:\ParkNear\parking_slot\runs\detect\train\weights\best.pt")

# Camera setup
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Camera not accessible.")
    exit()

# Track timing
last_upload_time = 0
last_gemini_analysis = 0

# =========================
# 🧩 HELPER FUNCTIONS
# =========================

def is_overlap(box1, box2):
    """Check overlap between two bounding boxes."""
    x1, y1, x2, y2 = box1
    xa1, ya1, xa2, ya2 = box2
    return not (x2 < xa1 or x1 > xa2 or y2 < ya1 or y1 > ya2)


def analyze_with_gemini(image_path):
    """Send an image to Gemini for descriptive parking analysis."""
    try:
        with open(image_path, "rb") as img:
            image_bytes = img.read()
        print("🤖 Sending frame to Gemini for analysis...")

        response = gemini_model.generate_content(
            [
                "Analyze this parking area image. "
                "Describe how many cars are visible and whether the parking looks full or empty. "
                "Give a short summary only.",
                {"mime_type": "image/jpeg", "data": image_bytes},
            ]
        )

        if response and response.text:
            description = response.text.strip()
            print("💬 Gemini Insight:", description)

            # Save result in Firestore
            db.collection("gemini_analysis").document("latest").set({
                "description": description,
                "timestamp": firestore.SERVER_TIMESTAMP
            })
        else:
            print("⚠️ Gemini returned no description.")

    except Exception as e:
        if "429" in str(e):
            print("⚠️ Gemini quota exceeded. Pausing for 1 hour to avoid more errors...")
            time.sleep(3600)  # wait 1 hour before retrying
        else:
            print("🚨 Gemini analysis failed:", e)


# =========================
# 🎥 MAIN CAMERA LOOP
# =========================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect parking slots
    parking_results = parking_slot_model(frame, conf=0.4, verbose=False)
    parking_boxes = []
    for result in parking_results:
        for box in result.boxes:
            cls = result.names[int(box.cls[0])]
            if cls.lower() == "parking lot":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                parking_boxes.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
                cv2.putText(frame, "Parking Slot", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

    # Detect toy cars
    toy_results = toy_car_model(frame, conf=0.4, verbose=False)
    car_boxes = []
    for result in toy_results:
        for box in result.boxes:
            cls = result.names[int(box.cls[0])]
            if cls.lower() == "car":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                car_boxes.append((x1, y1, x2, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "Car", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Determine parking availability (auto slot numbering left to right)
    parking_boxes.sort(key=lambda box: box[0])  # Sort left to right
    parking_status = {}
    for i, pbox in enumerate(parking_boxes):
        occupied = any(is_overlap(pbox, cbox) for cbox in car_boxes)
        status = "Occupied" if occupied else "Available"
        color = (0, 0, 255) if occupied else (0, 255, 0)
        cv2.rectangle(frame, (pbox[0], pbox[1]), (pbox[2], pbox[3]), color, 2)
        cv2.putText(frame, f"Slot {i+1}: {status}", (pbox[0], pbox[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        parking_status[f"Parking Slot {i+1}"] = status

    # ✅ Real-time update to Firestore
    doc_ref.set(parking_status, merge=True)

    # Upload snapshot every 3 seconds
    current_time = time.time()
    if current_time - last_upload_time > 3:
        snapshot_path = "frame.jpg"
        cv2.imwrite(snapshot_path, frame)
        upload_result = cloudinary.uploader.upload(snapshot_path, folder="parking_cameras")
        image_url = upload_result.get("secure_url")
        print("📷 Uploaded snapshot:", image_url)

        db.collection("camera").document("camera 1").set({
            "camera": "1",
            "name": "Prototype Parking Area",
            "url": image_url,
            "timestamp": firestore.SERVER_TIMESTAMP
        }, merge=True)

        last_upload_time = current_time

    # Gemini analysis every 10 seconds
    if current_time - last_gemini_analysis > 10:
        cv2.imwrite("gemini_frame.jpg", frame)
        analyze_with_gemini("gemini_frame.jpg")
        last_gemini_analysis = current_time

    # Display live feed
    frame = cv2.resize(frame, (900, 600))
    cv2.imshow("🚗 YOLO + Gemini Parking Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
