import os
from ultralytics import YOLO
from pathlib import Path
import cv2

_MODEL = None

def get_model(model_path="models/yolov8n.pt"):
    global _MODEL
    if _MODEL is None:
        # if model exists as file, pass path, else pass model name and ultralytics may download/load
        if Path(model_path).exists():
            _MODEL = YOLO(str(Path(model_path)))
        else:
            # pass name (ultralytics will attempt to resolve/download)
            _MODEL = YOLO(model_path)
    return _MODEL

def detect_on_image(image_bgr, conf=0.25):
    """
    image_bgr: OpenCV BGR image (numpy)
    returns: list of detections: {'bbox':[x1,y1,x2,y2], 'confidence':float, 'class_id':int, 'class_name':str}
    """
    model = get_model()
    results = model(image_bgr, conf=conf)[0]
    detections = []
    if getattr(results, "boxes", None) is not None:
        for box in results.boxes:
            bbox = box.xyxy[0].cpu().numpy().tolist()
            confv = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id] if hasattr(model, "names") else str(cls_id)
            detections.append({
                "bbox": bbox,
                "confidence": confv,
                "class_id": cls_id,
                "class_name": cls_name
            })
    return detections
