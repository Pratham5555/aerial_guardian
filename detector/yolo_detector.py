import numpy as np
from ultralytics import YOLO


class YOLODetector:
    """
    Wraps YOLOv8n for person detection on drone footage.
    Most of the work here is filtering - the raw model spits out
    a ton of tiny detections that aren't useful.
    """

    def __init__(self, config):
        det_cfg = config["detector"]
        self.model = YOLO(det_cfg["model_path"])
        self.target_classes = det_cfg["target_classes"]
        self.conf_thresh = det_cfg["confidence_threshold"]
        self.iou_thresh = det_cfg["nms_iou_threshold"]
        self.input_size = det_cfg["input_size"]
        self.min_bbox_area = det_cfg.get("min_bbox_area", 100)
        self.max_bbox_area = det_cfg.get("max_bbox_area", 50000)

    def detect(self, frame):
        """
        Run detection on a single frame.
        Returns detections as numpy array: [[x1, y1, x2, y2, conf], ...]
        """
        results = self.model(
            frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            imgsz=self.input_size,
            classes=self.target_classes,
            verbose=False,
        )

        # scale area thresholds relative to frame size
        # the config values assume ~1080p, so we scale proportionally
        # without this, 4K footage gets all its detections filtered out
        frame_h, frame_w = frame.shape[:2]
        ref_area = 1920 * 1080
        frame_area = frame_w * frame_h
        area_scale = frame_area / ref_area

        min_area = self.min_bbox_area * area_scale
        max_area = self.max_bbox_area * area_scale

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())

                # filter by bbox area
                # this catches the really tiny noise detections
                w = xyxy[2] - xyxy[0]
                h = xyxy[3] - xyxy[1]
                area = w * h

                if area < min_area:
                    continue
                if area > max_area:
                    continue

                # aspect ratio sanity check
                # person bboxes shouldn't be super wide/flat
                # learned this the hard way - was getting detections on car roofs
                if w > 0 and h > 0:
                    aspect = h / w
                    if aspect < 0.5:  # too wide, probably not a person
                        continue

                detections.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf])

        if len(detections) == 0:
            return np.empty((0, 5))

        return np.array(detections)
