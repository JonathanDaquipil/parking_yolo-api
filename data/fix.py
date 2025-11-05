import os

images_train = r"C:\ParkNear\camera_integration\data\images\train"
labels_train = r"C:\ParkNear\camera_integration\data\labels\train"

missing_labels = []
for img in os.listdir(images_train):
    name, _ = os.path.splitext(img)
    label_file = os.path.join(labels_train, f"{name}.txt")
    if not os.path.exists(label_file):
        missing_labels.append(img)

print("🧾 Missing label files for:")
for f in missing_labels:
    print("  -", f)
print(f"Total missing: {len(missing_labels)}")
