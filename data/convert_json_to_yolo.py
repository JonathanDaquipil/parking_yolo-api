import json
import os

# Path to your notes.json file
json_path = r"C:\ParkNear\camera_integration\data\notes.json"

# Folder for saving YOLO label text files
labels_folder = r"C:\ParkNear\camera_integration\data\labels"
os.makedirs(labels_folder, exist_ok=True)

# Load JSON
with open(json_path, "r") as f:
    data = json.load(f)

# Label name to class ID mapping
label_map = {
    "yellow car": 1,
    "red car": 0,
    "green car": 4,
    "blue car": 2,
    "violet car": 3
}

converted = 0
for item in data:
    if "annotations" not in item or not item["annotations"]:
        continue

    image_name = os.path.basename(item["filename"])
    txt_name = os.path.splitext(image_name)[0] + ".txt"
    label_path = os.path.join(labels_folder, txt_name)

    with open(label_path, "w") as out:
        for ann in item["annotations"]:
            if "class" not in ann or "bbox" not in ann:
                continue

            cls_name = ann["class"].lower()
            if cls_name not in label_map:
                continue

            x, y, w, h = ann["bbox"]  # [x_min, y_min, width, height]
            img_w = item.get("image_width", 640)
            img_h = item.get("image_height", 480)

            # Convert to YOLO normalized format
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            w_norm = w / img_w
            h_norm = h / img_h

            out.write(f"{label_map[cls_name]} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    converted += 1

print(f"✅ Converted {converted} images with bounding boxes to YOLO format!")
print(f"💾 Saved labels in: {labels_folder}")
