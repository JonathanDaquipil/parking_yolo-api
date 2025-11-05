import os
import base64
from google import generativeai as genai
from dotenv import load_dotenv

# Load .env (optional)
load_dotenv()

# ✅ Set your Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "AIzaSyBZ0EM-N9fbja0MPmjf6jezKa1VjBf8VZ0"
RESULTS_FILE = "gemini_results.json"


# Configure Gemini API
genai.configure(api_key=GEMINI_API_KEY)

# ✅ List all available Gemini models
AVAILABLE_MODELS = [m.name for m in genai.list_models()]
print("📋 Available Gemini Models:", AVAILABLE_MODELS)

# ✅ Prefer the latest and most stable flash/pro model
PREFERRED_MODELS = [
    "models/gemini-2.5-flash",
    "models/gemini-2.5-pro",
    "models/gemini-pro-latest",
    "models/gemini-flash-latest",
]

MODEL_NAME = None
for preferred in PREFERRED_MODELS:
    for available in AVAILABLE_MODELS:
        if preferred in available:
            MODEL_NAME = available
            break
    if MODEL_NAME:
        break

if not MODEL_NAME and AVAILABLE_MODELS:
    MODEL_NAME = AVAILABLE_MODELS[0]

if not MODEL_NAME:
    raise ValueError("❌ No Gemini model found! Please check your API key.")

print(f"✅ Using Gemini model: {MODEL_NAME}")
model = genai.GenerativeModel(MODEL_NAME)

# Paths to your datasets
CAR_FOLDER = r"C:\ParkNear\gemini_cars"
LOT_FOLDER = r"C:\ParkNear\gemini_lot"

def analyze_images_in_folder(folder_path, category):
    print(f"\n🔍 Analyzing {category} images from: {folder_path}")

    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return

    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not images:
        print(f"⚠️ No images found in {folder_path}")
        return

    for image_name in images:
        image_path = os.path.join(folder_path, image_name)
        try:
            with open(image_path, "rb") as img_file:
                image_bytes = img_file.read()

            if category == "car":
                prompt = (
                    "You are an AI model that detects toy cars or real cars in images. "
                    "Analyze this image and tell me if it contains a car, its size, and orientation. "
                    "Return the response in JSON format like this:\n"
                    "{ 'contains_car': true/false, 'description': 'text', 'confidence': 0.95 }"
                )
            elif category == "parking lot":
                prompt = (
                    "You are an AI model that detects parking areas or parking slots. "
                    "Analyze this image and describe the number of visible parking slots, "
                    "and whether they are empty or occupied. "
                    "Return the response in JSON format like this:\n"
                    "{ 'parking_slots_detected': 5, 'occupied_slots': 2, 'available_slots': 3, 'description': 'text' }"
                )

            # ✅ Use new SDK format for image+text
            response = model.generate_content(
                [
                    {"role": "user", "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_bytes}}
                    ]}
                ],
                generation_config={"response_mime_type": "application/json"},
            )

            print(f"\n📸 {category.upper()} IMAGE: {image_name}")
            print("🧠 Gemini Analysis:\n", response.text or "No response text received.")

        except Exception as e:
            print(f"🚨 Error analyzing {image_name}: {e}")

def main():
    print("🔍 Testing Gemini API connection...")
    try:
        test_response = model.generate_content([{"role": "user", "parts": [{"text": "Hello Gemini! Respond with 'API working'."}]}])
        print("✅ Gemini API connection:", test_response.text.strip())
    except Exception as e:
        print("❌ Gemini connection failed:", e)
        return

    # Analyze datasets
    analyze_images_in_folder(CAR_FOLDER, "car")
    analyze_images_in_folder(LOT_FOLDER, "parking lot")

if __name__ == "__main__":
    main()
