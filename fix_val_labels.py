import os
import shutil

train_dir = r"C:\ParkNear\dataset\labels\train"
val_dir = r"C:\ParkNear\dataset\labels\val"

# Copy train labels to val folder
for file in os.listdir(train_dir):
    if file.endswith(".txt"):
        shutil.copy(os.path.join(train_dir, file), os.path.join(val_dir, file))

print("✅ Copied training labels into validation folder.")
