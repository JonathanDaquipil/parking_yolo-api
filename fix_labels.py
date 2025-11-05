import os

# Path to your YOLO labels
label_dir = r"C:\ParkNear\dataset\labels\train"

# Mapping: old_class_id -> new_class_id
# Example: if 4 or 15 means parking lot, map them to 1
mapping = {
    0: 0,   # car stays car
    4: 1,   # parking lot becomes 1
    15: 1   # another possible parking lot ID
}

for filename in os.listdir(label_dir):
    if filename.endswith(".txt"):
        path = os.path.join(label_dir, filename)
        with open(path, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            cls = int(float(parts[0]))
            if cls in mapping:
                parts[0] = str(mapping[cls])
                new_lines.append(" ".join(parts) + "\n")

        with open(path, "w") as f:
            f.writelines(new_lines)

print("✅ Labels fixed successfully!")
