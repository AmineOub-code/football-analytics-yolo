"""Per-player speed (km/h) and covered distance (m) from pitch positions."""

from __future__ import annotations

from collections import deque

import numpy as np


class SpeedEstimator:
    """Estimates speed and total distance for each tracked player.

    Call `update` once per frame, in order. Speed is measured between the
    current position and the one `window` frames earlier, which smooths the
    jitter of detections. Jumps implying a speed above `max_speed_kmh`
    (bad homography, id switch) are ignored: the previous speed is kept and
    no distance is added.
    """

    def __init__(self, fps: float, window: int = 5, max_speed_kmh: float = 40.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.window = max(1, int(window))
        self.max_speed_kmh = float(max_speed_kmh)
        self.frame_idx = -1
        self._history: dict[int, deque[tuple[int, np.ndarray]]] = {}
        self._speed: dict[int, float] = {}
        self._distance: dict[int, float] = {}

    def _kmh(self, delta_m: float, delta_frames: int) -> float:
        return delta_m / (delta_frames / self.fps) * 3.6

    def update(
        self, tracker_ids: np.ndarray, positions_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Register this frame's positions.

        Returns:
            (speeds_kmh, total_distance_m), both shape (N,), aligned with inputs.
        """
        self.frame_idx += 1
        tracker_ids = np.asarray(tracker_ids).reshape(-1)
        positions_m = np.asarray(positions_m, dtype=np.float64).reshape(-1, 2)
        n = len(tracker_ids)
        speeds = np.zeros(n, dtype=np.float32)
        distances = np.zeros(n, dtype=np.float32)

        for i, (tid, pos) in enumerate(zip(tracker_ids.tolist(), positions_m)):
            tid = int(tid)
            history = self._history.get(tid)
            if history is not None and history:
                last_frame, last_pos = history[-1]
                gap = self.frame_idx - last_frame
                if gap > self.window:
                    # Lost for too long: restart the history from here.
                    history.clear()
                else:
                    step = float(np.linalg.norm(pos - last_pos))
                    if self._kmh(step, gap) > self.max_speed_kmh:
                        # Unrealistic jump: restart history, keep previous speed.
                        history.clear()
                    else:
                        self._distance[tid] = self._distance.get(tid, 0.0) + step
            if history is None:
                history = deque(maxlen=self.window + 1)
                self._history[tid] = history
            history.append((self.frame_idx, pos.copy()))

            if len(history) >= 2:
                first_frame, first_pos = history[0]
                delta = float(np.linalg.norm(pos - first_pos))
                speed = self._kmh(delta, self.frame_idx - first_frame)
                if speed <= self.max_speed_kmh:
                    self._speed[tid] = speed

            speeds[i] = self._speed.get(tid, 0.0)
            distances[i] = self._distance.get(tid, 0.0)

        return speeds, distances
