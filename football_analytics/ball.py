"""Ball trajectory cleaning: outlier removal and gap interpolation.

The ball is small, fast and often occluded, so raw detections are noisy.
These helpers operate on a per-frame list of xyxy boxes (or ``None`` when
the ball was not detected in that frame).
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence

import numpy as np

logger = logging.getLogger(__name__)

Box = np.ndarray | None


def _center(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float32)


def remove_ball_outliers(boxes: Sequence[Box], max_jump_px: float = 150.0) -> list[Box]:
    """Drop detections whose center jumps too far from the previous kept one.

    The allowed jump grows linearly with the number of frames since the last
    kept detection (``max_jump_px * frames_elapsed``), so the ball can be
    re-acquired after an occlusion.
    """
    cleaned: list[Box] = []
    last_center: np.ndarray | None = None
    last_idx = -1
    dropped = 0
    for idx, box in enumerate(boxes):
        if box is None:
            cleaned.append(None)
            continue
        box = np.asarray(box, dtype=np.float32).reshape(4)
        center = _center(box)
        if last_center is not None:
            allowed = max_jump_px * (idx - last_idx)
            if float(np.linalg.norm(center - last_center)) > allowed:
                cleaned.append(None)
                dropped += 1
                continue
        cleaned.append(box)
        last_center, last_idx = center, idx
    if dropped:
        logger.debug("Removed %d ball outlier(s)", dropped)
    return cleaned


def interpolate_ball_positions(boxes: Sequence[Box], max_gap: int = 20) -> list[Box]:
    """Linearly interpolate missing ball boxes across gaps of at most ``max_gap`` frames.

    Leading/trailing gaps and gaps longer than ``max_gap`` are left as ``None``.
    """
    result: list[Box] = [
        None if b is None else np.asarray(b, dtype=np.float32).reshape(4) for b in boxes
    ]
    known = [i for i, b in enumerate(result) if b is not None]
    for start, end in itertools.pairwise(known):
        gap = end - start - 1
        if gap == 0 or gap > max_gap:
            continue
        a, b = result[start], result[end]
        for k in range(1, gap + 1):
            t = k / (gap + 1)
            result[start + k] = (a + (b - a) * t).astype(np.float32)
    return result
