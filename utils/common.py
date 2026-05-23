import os
import yaml
import numpy as np


def load_config(path="configs/default.yaml"):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def setup_output_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)


# generate a consistent color per track id
# tried random colors first but they were too similar sometimes
_color_cache = {}

def get_color_for_id(track_id):
    if track_id not in _color_cache:
        # golden ratio trick for spreading hues
        hue = (track_id * 0.618033988749895) % 1.0
        # convert hue to rgb - keeping saturation and value high
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.95)
        _color_cache[track_id] = (int(b * 255), int(g * 255), int(r * 255))  # bgr for opencv
    return _color_cache[track_id]


def compute_iou(box1, box2):
    """plain iou between two boxes [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - inter
    if union == 0:
        return 0.0
    return inter / union
