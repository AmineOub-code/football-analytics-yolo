import numpy as np
import supervision as sv

from football_analytics.annotation import FrameAnnotator
from football_analytics.constants import PLAYER, REFEREE


def make_people():
    return sv.Detections(
        xyxy=np.array([[100, 100, 140, 200], [300, 120, 340, 220], [500, 80, 540, 180]], dtype=float),
        confidence=np.full(3, 0.9),
        class_id=np.array([PLAYER, PLAYER, REFEREE]),
        tracker_id=np.array([1, 2, 3]),
    )


def test_annotate_draws_without_mutating_input():
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    original = frame.copy()
    annotator = FrameAnnotator([(255, 0, 0), (0, 0, 255)])
    out = annotator.annotate(
        frame, make_people(), np.array([0, 1, -1]), np.array([150, 190, 158, 198.0]),
        holder_id=1, speeds={1: 23.4}, possession={0: 60.0, 1: 40.0},
    )
    assert out.shape == frame.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(frame, original)
    assert (out != frame).any()
    # team colours appear around the feet of each player
    assert (out[195:215, 95:145] == (255, 0, 0)).all(axis=-1).any()
    assert (out[215:235, 295:345] == (0, 0, 255)).all(axis=-1).any()
    # possession box drawn top-left
    assert (out[20:40, 20:250] != frame[20:40, 20:250]).any()


def test_annotate_empty_inputs():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    annotator = FrameAnnotator([(255, 0, 0), (0, 0, 255)])
    out = annotator.annotate(frame, sv.Detections.empty(), np.zeros(0, int), None, None, {}, {})
    np.testing.assert_array_equal(out, frame)
