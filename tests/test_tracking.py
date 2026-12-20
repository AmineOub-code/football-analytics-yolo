import numpy as np
import supervision as sv

from football_analytics.constants import BALL, GOALKEEPER, PLAYER, REFEREE
from football_analytics.detection import build_class_map, remap_detections
from football_analytics.tracking import PlayerTracker, select_ball


def make_dets(boxes, classes, conf=None):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    conf = np.full(len(boxes), 0.9) if conf is None else np.asarray(conf, dtype=float)
    return sv.Detections(xyxy=boxes, confidence=conf, class_id=np.asarray(classes, dtype=int))


def test_class_map_coco_and_finetuned():
    coco = {0: "person", 1: "bicycle", 32: "sports ball"}
    assert build_class_map(coco) == {0: PLAYER, 32: BALL}
    custom = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    assert build_class_map(custom) == {0: BALL, 1: GOALKEEPER, 2: PLAYER, 3: REFEREE}


def test_remap_drops_unknown_classes():
    dets = make_dets([[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 3, 3]], [0, 1, 32])
    out = remap_detections(dets, {0: PLAYER, 32: BALL})
    assert len(out) == 2
    assert list(out.class_id) == [PLAYER, BALL]


def test_select_ball_keeps_most_confident():
    dets = make_dets([[0, 0, 5, 5], [50, 50, 55, 55], [0, 0, 30, 80]], [BALL, BALL, PLAYER], [0.3, 0.8, 0.9])
    ball = select_ball(dets)
    assert len(ball) == 1
    np.testing.assert_allclose(ball.xyxy[0], [50, 50, 55, 55])


def test_tracker_keeps_ids_stable_and_separates_ball():
    tracker = PlayerTracker(frame_rate=25)
    seen = []
    for i in range(8):
        dets = make_dets(
            [[10 + 2 * i, 10, 40 + 2 * i, 90], [300 - i, 50, 330 - i, 130], [200, 200, 230, 280], [100 + i, 100, 108 + i, 108]],
            [PLAYER, GOALKEEPER, REFEREE, BALL],
        )
        people, ball = tracker.update(dets)
        assert len(ball) == 1 and ball.class_id[0] == BALL
        assert BALL not in set(people.class_id.tolist())
        assert (people.tracker_id >= 0).all()
        if i >= 2:
            seen.append(tuple(sorted(zip(people.class_id.tolist(), people.tracker_id.tolist()))))
    assert len(seen[-1]) == 3
    assert len(set(seen)) == 1, "tracker ids should stay stable on smooth motion"


def test_tracker_handles_empty_frames():
    tracker = PlayerTracker()
    people, ball = tracker.update(sv.Detections.empty())
    assert len(people) == 0 and len(ball) == 0
