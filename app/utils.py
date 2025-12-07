import cv2
from pathlib import Path
import numpy as np

def read_image_bgr(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img

def save_image_bgr(path, img_bgr):
    cv2.imwrite(str(path), img_bgr)
    return str(path)

def ensure_dirs(base_path):
    Path(base_path / "models").mkdir(parents=True, exist_ok=True)
    Path(base_path / "sample_images").mkdir(parents=True, exist_ok=True)
    Path(base_path / "outputs/images").mkdir(parents=True, exist_ok=True)
    Path(base_path / "outputs/annotations").mkdir(parents=True, exist_ok=True)
