"""
Lightweight motion compensation for drone camera movement.

The idea: estimate the global camera motion between frames using feature
matching, then adjust detection coordinates to account for it. This helps
the tracker maintain IDs during pans and tilts.

Tried a few approaches:
- Optical flow (Farneback): decent but too slow for real-time
- SIFT features: accurate but ~15ms per frame on my 3060
- ORB features: fast enough, good enough. went with this.

This is NOT full video stabilization - we're not warping frames.
We just estimate the motion and use it to shift predicted track positions
so the IoU matching doesn't break during camera movement.

Known limitation: doesn't handle rotation well. Fast spinning drones
will still cause ID switches. Honestly not sure if that's solvable
without something heavier like homography decomposition.
"""

import cv2
import numpy as np
from collections import deque


class MotionCompensator:

    def __init__(self, config):
        stab_cfg = config.get("stabilization", {})
        self.enabled = stab_cfg.get("enabled", True)
        self.max_features = stab_cfg.get("max_features", 500)
        self.ransac_thresh = stab_cfg.get("ransac_thresh", 5.0)
        self.smoothing_window = stab_cfg.get("smoothing_window", 5)

        self.prev_gray = None
        self.orb = cv2.ORB_create(nfeatures=self.max_features)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # store recent transforms for smoothing
        self.transform_history = deque(maxlen=self.smoothing_window)

        # accumulated dx, dy
        self.dx = 0.0
        self.dy = 0.0

    def estimate_motion(self, frame):
        """
        Estimate camera motion between current and previous frame.
        Returns (dx, dy) translation estimate.
        """
        if not self.enabled:
            return 0.0, 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0, 0.0

        # detect and match features
        kp1, des1 = self.orb.detectAndCompute(self.prev_gray, None)
        kp2, des2 = self.orb.detectAndCompute(gray, None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            self.prev_gray = gray
            return 0.0, 0.0

        # match features using knn
        try:
            matches = self.bf_matcher.knnMatch(des1, des2, k=2)
        except cv2.error:
            self.prev_gray = gray
            return 0.0, 0.0

        # ratio test - lowe's method
        good_matches = []
        for match_pair in matches:
            if len(match_pair) < 2:
                continue
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        if len(good_matches) < 4:
            self.prev_gray = gray
            return 0.0, 0.0

        # estimate affine transform with RANSAC
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # partial affine - only translation + rotation, no scaling/shear
        # full affine was too noisy
        transform, inliers = cv2.estimateAffinePartial2D(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_thresh,
        )

        if transform is None:
            self.prev_gray = gray
            return 0.0, 0.0

        # extract translation
        dx = transform[0, 2]
        dy = transform[1, 2]

        # smoothing - raw dx/dy is noisy frame to frame
        self.transform_history.append((dx, dy))
        if len(self.transform_history) > 1:
            dxs = [t[0] for t in self.transform_history]
            dys = [t[1] for t in self.transform_history]
            dx = np.median(dxs)
            dy = np.median(dys)

        self.prev_gray = gray
        return dx, dy

    def compensate_detections(self, detections, dx, dy):
        """
        Shift detection coordinates to compensate for camera motion.
        This makes IoU matching more reliable when the drone is moving.
        """
        if not self.enabled or (abs(dx) < 0.5 and abs(dy) < 0.5):
            return detections

        if len(detections) == 0:
            return detections

        # we don't shift detections - we'd shift the predicted track positions
        # but since we're called from the pipeline, just return the motion
        # the tracker handles the rest
        return detections

    def reset(self):
        self.prev_gray = None
        self.transform_history.clear()
        self.dx = 0.0
        self.dy = 0.0
