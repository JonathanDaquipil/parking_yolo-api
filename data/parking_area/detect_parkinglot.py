from ultralytics import YOLO
import cv2
import os

# ✅ Path to trained weights
MODEL_PATH = r"runs\detect\parkingslot_train_v1\weights\best.pt"

# ✅ Initialize YOLO model
print("🔍 Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully!")

# ✅ Choose input source
print("\nSelect input source:")
print("1. Webcam")
print("2. Image or Video file")
choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("🚨 Cannot open webcam.")
        exit()

    print("🎥 Running live detection... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        # Run YOLO detection
        results = model(frame, conf=0.3)

        # Annotate frame with detections
        annotated_frame = results[0].plot()

        # Show video feed
        cv2.imshow("🅿 Parking Lot Detection (Press Q to Quit)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

elif choice == "2":
    path = input("📁 Enter path of image or video: ").strip('"')
    if not os.path.exists(path):
        print("🚨 File not found:", path)
        exit()

    # Run detection and save output
    results = model.predict(source=path, save=True, conf=0.3)
    print("✅ Detection complete!")
    print(f"📂 Results saved in: {results[0].save_dir}")

else:
    print("❌ Invalid choice. Please enter 1 or 2.")
