"""
Visualization overlay for tracked objects.
Draws bounding boxes, trajectory trails, ID labels, FPS, track count.

Kept this simple on purpose - tried matplotlib overlay at first but
it was adding ~20ms per frame. Plain opencv drawing is fast enough.
"""

import cv2
import numpy as np
import time
from utils.common import get_color_for_id


class Visualizer:

    def __init__(self, config):
        vis_cfg = config.get("visualization", {})
        self.trail_length = vis_cfg.get("trail_length", 30)
        self.bbox_thickness = vis_cfg.get("bbox_thickness", 2)
        self.show_fps = vis_cfg.get("show_fps", True)
        self.show_track_count = vis_cfg.get("show_track_count", True)
        self.trail_thickness = vis_cfg.get("trail_thickness", 2)
        self.display_width = vis_cfg.get("display_width", 1280)

        # fps calculation - using rolling average
        self.fps_history = []
        self.fps_window = 30  # average over last 30 frames
        self.last_time = time.time()

    def draw(self, frame, tracks, extra_info=None):
        """
        Draw all overlays on frame.
        tracks: list of dicts with track_id, bbox, trail, confidence
        """
        display = frame.copy()

        # draw each track
        for track in tracks:
            track_id = track["track_id"]
            bbox = track["bbox"]
            conf = track.get("confidence", 0)
            trail = track.get("trail", [])
            color = get_color_for_id(track_id)

            # bounding box
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(display, (x1, y1), (x2, y2), color, self.bbox_thickness)

            # id label with confidence
            label = f"ID:{track_id} {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # label background - makes text readable over any background
            cv2.rectangle(
                display,
                (x1, y1 - label_size[1] - 6),
                (x1 + label_size[0] + 4, y1),
                color, -1
            )
            cv2.putText(
                display, label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA
            )

            # trajectory trail
            if len(trail) > 1:
                trail_pts = trail[-self.trail_length:]
                for i in range(1, len(trail_pts)):
                    pt1 = (int(trail_pts[i - 1][0]), int(trail_pts[i - 1][1]))
                    pt2 = (int(trail_pts[i][0]), int(trail_pts[i][1]))
                    # fade older points
                    alpha = i / len(trail_pts)
                    thick = max(1, int(self.trail_thickness * alpha))
                    cv2.line(display, pt1, pt2, color, thick, cv2.LINE_AA)

        # fps counter
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps_history.append(1.0 / dt)
        if len(self.fps_history) > self.fps_window:
            self.fps_history = self.fps_history[-self.fps_window:]

        avg_fps = np.mean(self.fps_history) if self.fps_history else 0

        if self.show_fps:
            fps_text = f"FPS: {avg_fps:.1f}"
            cv2.putText(
                display, fps_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2, cv2.LINE_AA
            )

        if self.show_track_count:
            count_text = f"Tracks: {len(tracks)}"
            cv2.putText(
                display, count_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2, cv2.LINE_AA
            )

        # extra info line (motion compensation status, etc)
        if extra_info:
            cv2.putText(
                display, extra_info,
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 200, 200), 1, cv2.LINE_AA
            )

        # resize for display if needed
        if self.display_width > 0:
            h, w = display.shape[:2]
            if w != self.display_width:
                scale = self.display_width / w
                new_h = int(h * scale)
                display = cv2.resize(display, (self.display_width, new_h))

        return display

    def reset_fps(self):
        self.fps_history = []
        self.last_time = time.time()
