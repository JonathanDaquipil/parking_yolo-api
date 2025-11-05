import cv2
from ultralytics import YOLO

# ✅ Load your trained YOLO model
model = YOLO("runs/detect/train/weights/best.pt")  # Change path if needed

# ✅ Open camera (0 or 1 depending on which camera you're using)
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ Camera not accessible.")
    exit()

print("📷 Camera started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # 🔍 Run detection
    results = model(frame, conf=0.1, verbose=False)

    # 🔢 Print number of detections
    detections = results[0].boxes
    print("🔎 Detected boxes:", len(detections))

    for box in detections:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        label = f"ID {cls_id} | {conf:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Terminal output
        print(f"✅ Detected ID {cls_id} with confidence {conf:.2f} at ({x1},{y1}) to ({x2},{y2})")

    # 🖼️ Show result
    cv2.imshow("YOLO Detection Test", frame)

    # 🚪 Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
