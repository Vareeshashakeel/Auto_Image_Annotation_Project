import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
import cv2

def write_pascal_voc(image_path, detections, save_path):
    """
    image_path: original image file path
    detections: list of dicts with bbox,class_name,confidence
    save_path: path to write xml (including file name)
    """
    img = cv2.imread(str(image_path))
    h, w, d = img.shape
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = Path(image_path).name
    ET.SubElement(root, "path").text = str(Path(image_path).absolute())

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(w)
    ET.SubElement(size, "height").text = str(h)
    ET.SubElement(size, "depth").text = str(d)

    for det in detections:
        x1,y1,x2,y2 = map(int, det['bbox'])
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = str(det['class_name'])
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(x1)
        ET.SubElement(bnd, "ymin").text = str(y1)
        ET.SubElement(bnd, "xmax").text = str(x2)
        ET.SubElement(bnd, "ymax").text = str(y2)
        ET.SubElement(obj, "confidence").text = f"{det.get('confidence',0):.6f}"

    pretty = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    with open(save_path, "w") as f:
        f.write(pretty)
    return save_path
