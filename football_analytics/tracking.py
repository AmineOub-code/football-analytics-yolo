"""Multi-object tracking of people (ByteTrack) plus single-ball selection."""

from __future__ import annotations

import numpy as np
import supervision as sv

from .constants import BALL, PEOPLE_CLASSES


def _make_bytetrack(frame_rate: int):
    """Return a ByteTrack instance from Roboflow ``trackers`` or older ``supervision``."""
    try:
        from trackers import ByteTrackTracker

        return ByteTrackTracker(
            frame_rate=frame_rate,
            lost_track_buffer=frame_rate,  # keep lost players ~1 s
            track_activation_threshold=0.25,
            high_conf_det_threshold=0.5,
            minimum_consecutive_frames=1,
        )
    except ImportError:  # supervision < 0.27 shipped ByteTrack itself
        return sv.ByteTrack(frame_rate=frame_rate)


def select_ball(detections: sv.Detections) -> sv.Detections:
    """Keep at most one ball: the most confident detection."""
    if detections.class_id is None:
        return detections[np.zeros(len(detections), dtype=bool)]
    balls = detections[detections.class_id == BALL]
    if len(balls) <= 1:
        return balls
    conf = balls.confidence if balls.confidence is not None else np.ones(len(balls))
    return balls[[int(np.argmax(conf))]]


class PlayerTracker:
    """Tracks goalkeepers, players and referees; returns the best ball separately."""

    def __init__(self, frame_rate: int = 25, nms_threshold: float = 0.5) -> None:
        self.frame_rate = frame_rate
        self.nms_threshold = nms_threshold
        self._tracker = _make_bytetrack(frame_rate)

    def update(self, detections: sv.Detections) -> tuple[sv.Detections, sv.Detections]:
        ball = select_ball(detections)

        if detections.class_id is None or len(detections) == 0:
            people = detections[np.zeros(len(detections), dtype=bool)]
        else:
            people = detections[np.isin(detections.class_id, PEOPLE_CLASSES)]
        if len(people) and people.confidence is not None:
            people = people.with_nms(threshold=self.nms_threshold, class_agnostic=True)

        if hasattr(self._tracker, "update_with_detections"):
            tracked = self._tracker.update_with_detections(people)
        else:
            tracked = self._tracker.update(people)

        if tracked.tracker_id is None:
            tracked.tracker_id = np.full(len(tracked), -1, dtype=int)
        tracked = tracked[tracked.tracker_id >= 0]  # drop not-yet-confirmed tracks
        return tracked, ball

    def reset(self) -> None:
        self._tracker = _make_bytetrack(self.frame_rate)
