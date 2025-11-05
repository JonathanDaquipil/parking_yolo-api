from ultralytics import YOLO
import cv2
import os

# ✅ Load your trained YOLO model (update this path if needed)
MODEL_PATH = r"runs\detect\toycar_train_v113\weights\best.pt"

# ✅ Initialize YOLO model
print("🔍 Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully!")

# ✅ Option to choose webcam or file
print("\nChoose input source:")
print("1. Webcam")
print("2. Image or Video file")
choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    # Use webcam
    cap = cv2.VideoCapture(1)  # 0 = default camera
    if not cap.isOpened():
        print("🚨 Cannot open webcam.")
        exit()

    print("🎥 Running live detection... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        # Run detection
        results = model(frame)

        # Plot the results
        annotated_frame = results[0].plot()

        # Show the frame
        cv2.imshow("🚗 Toy Car Detection (Press Q to quit)", annotated_frame)

        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

elif choice == "2":
    path = input("📁 Enter the path of the image or video: ").strip('"')
    if not os.path.exists(path):
        print("🚨 File not found:", path)
        exit()

    # Run prediction
    results = model.predict(source=path, save=True, conf=0.5)
    print("✅ Detection complete!")
    print(f"📂 Results saved in: {results[0].save_dir}")

else:
    print("❌ Invalid choice. Please enter 1 or 2.")
