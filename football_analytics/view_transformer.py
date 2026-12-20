"""Perspective transform from broadcast-camera pixels to pitch coordinates (metres)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PitchConfig:
    """Pitch dimensions in metres (FIFA standard by default)."""

    length: float = 105.0
    width: float = 68.0

    @property
    def corners(self) -> np.ndarray:
        """Pitch corners in metres: top-left, top-right, bottom-right, bottom-left."""
        return np.array(
            [[0.0, 0.0], [self.length, 0.0], [self.length, self.width], [0.0, self.width]],
            dtype=np.float32,
        )


class ViewTransformer:
    """Maps image points to a top-down plane with a homography.

    Args:
        source: (4, 2) pixel coordinates of a known rectangle on the pitch.
        target: (4, 2) coordinates of the same rectangle in metres.
    """

    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        source = np.asarray(source, dtype=np.float32).reshape(-1, 2)
        target = np.asarray(target, dtype=np.float32).reshape(-1, 2)
        if source.shape != (4, 2) or target.shape != (4, 2):
            raise ValueError("source and target must both have shape (4, 2)")
        self.source = source
        self.target = target
        self.matrix = cv2.getPerspectiveTransform(source, target)

    @classmethod
    def from_pixel_corners(
        cls,
        source: np.ndarray,
        pitch: PitchConfig | None = None,
        target_region: np.ndarray | None = None,
    ) -> ViewTransformer:
        """Build a transformer from 4 pixel points.

        If `target_region` is None, the 4 points are assumed to be the full pitch
        corners (top-left, top-right, bottom-right, bottom-left). Otherwise
        `target_region` gives the matching (4, 2) coordinates in metres.
        """
        pitch = pitch or PitchConfig()
        target = pitch.corners if target_region is None else np.asarray(target_region, np.float32)
        return cls(source, target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Transform (N, 2) image points to (N, 2) pitch points in metres."""
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if points.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        transformed = cv2.perspectiveTransform(points.reshape(-1, 1, 2), self.matrix)
        return transformed.reshape(-1, 2).astype(np.float32)
