import os

img_dir = r"C:\ParkNear\camera_integration\data\images\train"
lbl_dir = r"C:\ParkNear\camera_integration\data\labels\train"

missing = []
for img in os.listdir(img_dir):
    name, _ = os.path.splitext(img)
    if not os.path.exists(os.path.join(lbl_dir, name + ".txt")):
        missing.append(img)

print(f"Missing labels for {len(missing)} images:", missing[:10])
