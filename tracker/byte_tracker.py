"""
ByteTrack implementation adapted for drone person tracking.

Couldn't find a clean pip-installable bytetrack, so I pulled the core
association logic from the original repo and simplified it.
Reference: https://github.com/ifzhang/ByteTrack

Main idea: two-stage association.
1. Match high-confidence detections to existing tracks using IoU.
2. Match remaining low-confidence detections to unmatched tracks.
This second step is what makes ByteTrack good for small/occluded targets
where confidence dips below the usual threshold.

Tried DeepSORT first but the ReID features didn't help much for
tiny person blobs from 50m altitude - they all look the same.
ByteTrack's motion-only approach was more stable.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict


class KalmanBoxTracker:
    """
    Kalman filter for a single bounding box.
    State: [x_center, y_center, area, aspect_ratio, vx, vy, va, var]

    Using filterpy was overkill honestly, the constant velocity model
    with manual updates works fine for this use case.
    """

    _count = 0

    def __init__(self, bbox):
        # [x1, y1, x2, y2] -> [cx, cy, area, ratio]
        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        area = w * h
        ratio = w / max(h, 1e-6)

        self.state = np.array([cx, cy, area, ratio, 0, 0, 0, 0], dtype=np.float64)
        self.hits = 1
        self.time_since_update = 0
        self.age = 0
        self.conf = bbox[4] if len(bbox) > 4 else 0.5

        # for trajectory
        self.history = [(cx, cy)]

    def predict(self):
        # constant velocity update
        self.state[0] += self.state[4]
        self.state[1] += self.state[5]
        self.state[2] += self.state[6]
        self.state[3] += self.state[7]

        # keep area positive
        if self.state[2] < 0:
            self.state[2] = 0

        self.age += 1
        self.time_since_update += 1
        return self._state_to_bbox()

    def update(self, bbox):
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        area = w * h
        ratio = w / max(h, 1e-6)

        new_state = np.array([cx, cy, area, ratio])

        # simple exponential smoothing on velocity
        # tried alpha=0.3 and 0.7, settled on 0.5 as reasonable middle ground
        alpha = 0.5
        vel = new_state - self.state[:4]
        self.state[4:] = alpha * vel + (1 - alpha) * self.state[4:]
        self.state[:4] = new_state

        self.hits += 1
        self.time_since_update = 0
        self.conf = bbox[4] if len(bbox) > 4 else self.conf

        self.history.append((cx, cy))

    def _state_to_bbox(self):
        cx, cy, area, ratio = self.state[:4]
        area = max(area, 1.0)
        ratio = max(ratio, 1e-6)
        w = np.sqrt(abs(area * ratio))
        h = area / max(w, 1e-6)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def get_bbox(self):
        return self._state_to_bbox()

    def get_center(self):
        return (self.state[0], self.state[1])


def iou_batch(bb_test, bb_gt):
    """vectorized iou computation"""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - inter
    iou = inter / np.maximum(union, 1e-6)
    return iou


def linear_assignment(cost_matrix, thresh):
    """hungarian matching with threshold"""
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), \
               list(range(cost_matrix.shape[0])), \
               list(range(cost_matrix.shape[1]))

    # nan guard - can happen when predicted bbox collapses
    cost_matrix = np.nan_to_num(cost_matrix, nan=1.0, posinf=1.0, neginf=0.0)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches = []
    unmatched_a = list(range(cost_matrix.shape[0]))
    unmatched_b = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] > thresh:
            continue
        matches.append([r, c])
        if r in unmatched_a:
            unmatched_a.remove(r)
        if c in unmatched_b:
            unmatched_b.remove(c)

    return np.array(matches).reshape(-1, 2) if matches else np.empty((0, 2), dtype=int), \
           unmatched_a, unmatched_b


class BYTETracker:
    """
    ByteTrack multi-object tracker.

    The two-pass association is the main thing that makes this work for
    drone footage - small distant people often have low confidence scores
    that would get thrown away by a single-threshold tracker.
    """

    def __init__(self, config):
        trk_cfg = config["tracker"]
        self.track_thresh = trk_cfg.get("track_thresh", 0.4)
        self.match_thresh = trk_cfg.get("match_thresh", 0.8)
        self.max_time_lost = trk_cfg.get("max_time_lost", 30)
        self.min_hits = trk_cfg.get("min_hits", 3)

        self.trackers = []
        self.frame_count = 0

    def update(self, detections):
        """
        Main update step.
        detections: np.array of shape (N, 5) -> [x1, y1, x2, y2, conf]
        Returns list of active tracks with their bboxes and ids.
        """
        self.frame_count += 1

        # predict new locations for existing tracks
        predicted_boxes = []
        for t in self.trackers:
            pred = t.predict()
            predicted_boxes.append(pred)

        # split detections into high and low confidence
        if len(detections) > 0:
            high_mask = detections[:, 4] >= self.track_thresh
            low_mask = ~high_mask
            dets_high = detections[high_mask]
            dets_low = detections[low_mask]
        else:
            dets_high = np.empty((0, 5))
            dets_low = np.empty((0, 5))

        # --- first association: high conf dets vs all tracks ---
        if len(predicted_boxes) > 0 and len(dets_high) > 0:
            pred_arr = np.array(predicted_boxes)
            iou_matrix = iou_batch(dets_high[:, :4], pred_arr)
            cost = 1.0 - iou_matrix
            matches_1, unmatched_dets_1, unmatched_trks_1 = linear_assignment(
                cost, 1.0 - self.match_thresh
            )
        else:
            matches_1 = np.empty((0, 2), dtype=int)
            unmatched_dets_1 = list(range(len(dets_high)))
            unmatched_trks_1 = list(range(len(self.trackers)))

        # apply first round matches
        for m in matches_1:
            self.trackers[m[1]].update(dets_high[m[0]])

        # --- second association: low conf dets vs remaining tracks ---
        remaining_trackers = [self.trackers[i] for i in unmatched_trks_1]
        if len(remaining_trackers) > 0 and len(dets_low) > 0:
            rem_boxes = np.array([t.get_bbox() for t in remaining_trackers])
            iou_matrix_2 = iou_batch(dets_low[:, :4], rem_boxes)
            cost_2 = 1.0 - iou_matrix_2
            # more permissive for second pass - these are low-conf dets that
            # we'd rather associate than lose the track entirely
            matches_2, unmatched_dets_2, unmatched_trks_2 = linear_assignment(
                cost_2, 0.7
            )
        else:
            matches_2 = np.empty((0, 2), dtype=int)
            unmatched_trks_2 = list(range(len(remaining_trackers)))

        for m in matches_2:
            remaining_trackers[m[1]].update(dets_low[m[0]])

        # create new tracks for unmatched high-confidence detections
        for i in unmatched_dets_1:
            if dets_high[i][4] >= self.track_thresh:
                new_tracker = KalmanBoxTracker(dets_high[i])
                self.trackers.append(new_tracker)

        # remove dead tracks
        self.trackers = [
            t for t in self.trackers
            if t.time_since_update <= self.max_time_lost
        ]

        # build output - only return confirmed tracks
        outputs = []
        for t in self.trackers:
            if t.time_since_update > 0:
                continue
            if t.hits < self.min_hits and self.frame_count > self.min_hits:
                continue

            bbox = t.get_bbox()
            outputs.append({
                "track_id": t.id,
                "bbox": bbox,
                "confidence": t.conf,
                "center": t.get_center(),
                "trail": list(t.history),
            })

        return outputs

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0
