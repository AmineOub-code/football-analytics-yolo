"""Camera motion compensation for broadcast footage.

TV cameras pan and zoom, so a pixel->pitch homography calibrated on the first
frame drifts. The pitch is a plane, so the motion between two frames is itself
a homography. We estimate it with sparse optical flow on pitch features
(lines, grass texture), ignoring players, and chain it back to frame 0:

    pixel(t) --C_t--> pixel(0) --H_pitch--> metres
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraMotionEstimator:
    """Cumulative homography mapping current-frame pixels to first-frame pixels."""

    def __init__(
        self,
        scale: float = 0.5,
        max_corners: int = 500,
        min_matches: int = 25,
        ransac_px: float = 3.0,
    ) -> None:
        self.scale = scale
        self.max_corners = max_corners
        self.min_matches = min_matches
        self.ransac_px = ransac_px
        self._prev_gray: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self.to_first = np.eye(3, dtype=np.float64)  # current pixels -> frame-0 pixels
        self.failures = 0

    def _prepare(self, frame: np.ndarray, boxes: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # pitch = green-ish pixels; dilate so the white lines on it are kept
        mask = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        if boxes is not None:
            for x1, y1, x2, y2 in (np.asarray(boxes, np.float32) * self.scale).astype(int):
                cv2.rectangle(mask, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 0, cv2.FILLED)
        return gray, mask

    def update(self, frame: np.ndarray, people_boxes: np.ndarray | None = None) -> np.ndarray:
        """Feed the next frame (in order). Returns the 3x3 matrix current -> first frame."""
        gray, mask = self._prepare(frame, people_boxes)
        if self._prev_gray is not None:
            step = self._estimate(self._prev_gray, self._prev_mask, gray)
            if step is None:
                self.failures += 1
            else:
                self.to_first = self.to_first @ step
        self._prev_gray, self._prev_mask = gray, mask
        return self.to_first

    def _estimate(self, prev: np.ndarray, prev_mask: np.ndarray, curr: np.ndarray) -> np.ndarray | None:
        pts = cv2.goodFeaturesToTrack(prev, self.max_corners, 0.01, 8, mask=prev_mask, blockSize=7)
        if pts is None or len(pts) < self.min_matches:
            return None
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, pts, None, winSize=(21, 21), maxLevel=3)
        ok = status.ravel() == 1
        if ok.sum() < self.min_matches:
            return None
        p_prev, p_curr = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
        h, inliers = cv2.findHomography(p_curr, p_prev, cv2.RANSAC, self.ransac_px)  # curr -> prev
        if h is None or inliers is None or inliers.sum() < self.min_matches:
            return None
        s = np.diag([self.scale, self.scale, 1.0])
        return np.linalg.inv(s) @ h @ s  # back to full-resolution pixels

    @staticmethod
    def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, np.float32).reshape(-1, 2)
        if len(points) == 0:
            return points
        return cv2.perspectiveTransform(points[None], matrix.astype(np.float32))[0]
