import os
import xml.etree.ElementTree as ET

# Directories
xml_dir = 'dataset/annotations/train'
output_dir = 'dataset/labels/train'

# Create output dir if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Class mapping (edit this based on your object classes)
class_mapping = {
    'car': 0  # Replace/add more if needed
}

def convert(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

for filename in os.listdir(xml_dir):
    if not filename.endswith(".xml"):
        continue

    xml_path = os.path.join(xml_dir, filename)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_width = int(root.find('size/width').text)
    image_height = int(root.find('size/height').text)

    yolo_lines = []
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        if class_name not in class_mapping:
            continue
        class_id = class_mapping[class_name]
        xml_box = obj.find('bndbox')
        xmin = int(xml_box.find('xmin').text)
        xmax = int(xml_box.find('xmax').text)
        ymin = int(xml_box.find('ymin').text)
        ymax = int(xml_box.find('ymax').text)

        bbox = (xmin, xmax, ymin, ymax)
        yolo_bbox = convert((image_width, image_height), bbox)
        yolo_line = f"{class_id} " + " ".join([f"{a:.6f}" for a in yolo_bbox])
        yolo_lines.append(yolo_line)

    out_filename = os.path.splitext(filename)[0] + ".txt"
    out_path = os.path.join(output_dir, out_filename)
    with open(out_path, "w") as f:
        f.write("\n".join(yolo_lines))

print("✅ Conversion complete! YOLO labels saved in:", output_dir)
