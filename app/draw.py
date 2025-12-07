import cv2
import numpy as np

DEFAULT_COLORS = [
    (0,255,0),(255,0,0),(0,0,255),(255,255,0),(255,0,255),(0,255,255)
]

def draw_boxes(image_bgr, detections, thickness=2, label_inside=True):
    """
    image_bgr: numpy BGR image
    detections: list of dicts with 'bbox','confidence','class_name'
    """
    img = image_bgr.copy()
    h, w = img.shape[:2]
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = map(int, det['bbox'])
        color = DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        cv2.rectangle(img, (x1,y1), (x2,y2), color, thickness)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        if label_inside:
            yy = y1 + th + 6
            cv2.rectangle(img, (x1, y1), (x1 + tw + 6, yy + baseline), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)
        else:
            # above box
            y_top = max(y1 - th - baseline - 6, 0)
            cv2.rectangle(img, (x1, y_top), (x1 + tw + 6, y_top + th + baseline), color, -1)
            cv2.putText(img, label, (x1 + 3, y_top + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)
    return img
