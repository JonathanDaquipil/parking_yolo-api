import cv2
import os
import json
from google import generativeai as genai

# ✅ Gemini API key
GEMINI_API_KEY = "AIzaSyBZ0EM-N9fbja0MPmjf6jezKa1VjBf8VZ0"
genai.configure(api_key=GEMINI_API_KEY)

# ✅ Choose a working Gemini model
model = genai.GenerativeModel("models/gemini-2.5-flash")

def analyze_with_gemini(image_path, category):
    """Analyze an image with Gemini and return JSON result"""
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    if category == "car":
        prompt = (
            "You are an AI model that detects cars (including toy cars) in images. "
            "Return a JSON like: {'contains_car': true/false, 'confidence': 0.95, 'description': 'text'}"
        )
    elif category == "parking":
        prompt = (
            "You are an AI model that detects parking areas or parking slots. "
            "Return JSON like: {'parking_slots_detected': 5, 'occupied_slots': 2, 'available_slots': 3, 'description': 'text'}"
        )

    response = model.generate_content(
        [prompt, {"mime_type": "image/jpeg", "data": image_bytes}],
        generation_config={"response_mime_type": "application/json"},
    )

    try:
        result_json = json.loads(response.text)
        return result_json
    except Exception as e:
        print("⚠️ Could not parse JSON:", e)
        print("Gemini raw response:", response.text)
        return None


def capture_and_test():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Camera not found.")
        return

    print("🎥 Press SPACE to capture frame (analyzes parking), 'q' to quit.")
    status_text = "Waiting for analysis..."

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Overlay the last known status on the frame
        cv2.putText(frame, status_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0) if "Available" in status_text else (0, 0, 255), 2)

        cv2.imshow("🚗 Gemini Parking Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # Press SPACE to capture and analyze
            img_path = "gemini_frame.jpg"
            cv2.imwrite(img_path, frame)
            print("📸 Frame captured! Sending to Gemini...")

            result = analyze_with_gemini(img_path, category="parking")

            if result:
                # Extract slots info
                detected = result.get("parking_slots_detected", 0)
                occupied = result.get("occupied_slots", 0)
                available = result.get("available_slots", 0)
                desc = result.get("description", "No description")

                # Build display text
                status_text = f"Slots: {detected} | Occupied: {occupied} | Available: {available}"
                print(f"✅ Gemini Response:\n{result}")
                print(f"🧠 Description: {desc}")
            else:
                status_text = "⚠️ Analysis failed!"

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_and_test()
