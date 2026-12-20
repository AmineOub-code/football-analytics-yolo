"""End-to-end pipeline test on a synthetic clip with a fake detector (no weights, no network)."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from football_analytics.constants import BALL, PLAYER
from football_analytics.pipeline import PipelineConfig, run_pipeline

W, H, N = 640, 360, 30
TEAM_BGR = [(0, 0, 220), (220, 60, 0)]


def _player_boxes(t: int) -> list[tuple[np.ndarray, int]]:
    boxes = []
    for i in range(6):
        x = 40 + i * 95 + t * 2
        y = 80 + (i % 2) * 120
        boxes.append((np.array([x, y, x + 24, y + 60], np.float32), i % 2))
    return boxes


def _ball_box(t: int) -> np.ndarray:
    x, y = 60 + t * 2 + 30, 80 + 58
    return np.array([x - 4, y - 4, x + 4, y + 4], np.float32)


def _make_clip(path: str) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for t in range(N):
        frame = np.full((H, W, 3), (40, 140, 40), np.uint8)
        for box, team in _player_boxes(t):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, (y1 + y2) // 2), TEAM_BGR[team], -1)  # jersey
            cv2.rectangle(frame, (x1, (y1 + y2) // 2), (x2, y2), (30, 30, 30), -1)  # shorts
        writer.write(frame)
    writer.release()


class FakeDetector:
    def __init__(self) -> None:
        self.t = 0
        self.calls = 0

    def _detect(self) -> sv.Detections:
        boxes = [b for b, _ in _player_boxes(self.t)] + [_ball_box(self.t)]
        class_id = [PLAYER] * (len(boxes) - 1) + [BALL]
        self.t += 1
        return sv.Detections(
            xyxy=np.stack(boxes), confidence=np.full(len(boxes), 0.9, np.float32),
            class_id=np.array(class_id),
        )

    def detect_batch(self, frames: list[np.ndarray]) -> list[sv.Detections]:
        self.calls += 1
        return [self._detect() for _ in frames]


class ExplodingDetector:
    def detect_batch(self, frames):  # pragma: no cover - must never be called
        raise AssertionError("detector should not run when the cache exists")


def test_pipeline_end_to_end_and_cache(tmp_path):
    src = str(tmp_path / "clip.mp4")
    _make_clip(src)
    cache = tmp_path / "tracks.pkl"
    cfg = PipelineConfig(radar=False, cache_path=str(cache), batch_size=4)

    detector = FakeDetector()
    summary = run_pipeline(src, str(tmp_path / "out.mp4"), cfg, detector=detector)
    assert summary["frames"] == N
    assert detector.calls > 0
    assert cache.exists()
    assert (tmp_path / "out.mp4").stat().st_size > 0
    # two clearly different team colours were found (red vs blue jerseys)
    c0, c1 = (np.array(c, float) for c in summary["team_colors_bgr"])
    assert np.linalg.norm(c0 - c1) > 100

    # second run reuses the cache: the detector must not be called
    summary2 = run_pipeline(src, str(tmp_path / "out2.mp4"), cfg, detector=ExplodingDetector())
    assert summary2["frames"] == N
