import numpy as np
import pytest
import supervision as sv

from football_analytics.team_classifier import (
    TeamAssigner,
    TeamClassifier,
    extract_jersey_color,
    get_crops,
    resolve_goalkeepers_team,
)

GRASS = (34, 139, 34)
RED = (30, 30, 210)
BLUE = (210, 60, 20)


def make_crop(jersey, seed=0, h=80, w=40):
    rng = np.random.default_rng(seed)
    crop = np.empty((h, w, 3), dtype=np.float32)
    crop[:] = GRASS
    crop[int(h * 0.15) : int(h * 0.6), int(w * 0.25) : int(w * 0.75)] = jersey
    crop[int(h * 0.6) : int(h * 0.9), int(w * 0.3) : int(w * 0.7)] = (20, 20, 20)
    crop += rng.normal(0, 8, crop.shape)
    return np.clip(crop, 0, 255).astype(np.uint8)


def test_extract_jersey_color_ignores_grass():
    color = extract_jersey_color(make_crop(RED))
    assert np.abs(color - np.array(RED)).max() < 40


def test_extract_jersey_color_empty():
    assert extract_jersey_color(np.zeros((0, 0, 3), np.uint8)).shape == (3,)


def test_fit_predict_separates_teams():
    reds = [make_crop(RED, seed=i) for i in range(10)]
    blues = [make_crop(BLUE, seed=100 + i) for i in range(10)]
    clf = TeamClassifier().fit(reds + blues)
    pr, pb = clf.predict(reds), clf.predict(blues)
    assert len(set(pr)) == 1 and len(set(pb)) == 1 and pr[0] != pb[0]
    colors = clf.team_colors
    assert np.abs(np.array(colors[pr[0]]) - RED).max() < 40
    assert np.abs(np.array(colors[pb[0]]) - BLUE).max() < 40


def test_fit_requires_enough_crops():
    with pytest.raises(ValueError):
        TeamClassifier().fit([make_crop(RED)])


def test_predict_empty():
    clf = TeamClassifier().fit([make_crop(RED, i) for i in range(3)] + [make_crop(BLUE, 9 + i) for i in range(3)])
    assert clf.predict([]).shape == (0,)


def _frame_with(jersey, seed):
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[:] = GRASS
    frame[10:90, 30:70] = make_crop(jersey, seed=seed)
    return frame


def test_get_crops_clips_and_keeps_order():
    frame = _frame_with(RED, 0)
    det = sv.Detections(xyxy=np.array([[30, 10, 70, 90], [-10, -10, 20, 20]], float))
    crops = get_crops(frame, det)
    assert len(crops) == 2 and crops[0].shape == (80, 40, 3) and crops[1].shape == (20, 20, 3)


def test_team_assigner_majority_vote_is_stable():
    clf = TeamClassifier().fit([make_crop(RED, i) for i in range(5)] + [make_crop(BLUE, 50 + i) for i in range(5)])
    red_team = clf.predict([make_crop(RED, 999)])[0]
    assigner = TeamAssigner(clf)
    det = sv.Detections(xyxy=np.array([[30, 10, 70, 90]], float), tracker_id=np.array([7]))
    for s in range(5):
        assert assigner.assign(_frame_with(RED, s), det)[0] == red_team
    # One mislabelled frame (blue jersey) must not flip the stable team.
    assert assigner.assign(_frame_with(BLUE, 42), det)[0] == red_team


def test_team_assigner_empty():
    clf = TeamClassifier().fit([make_crop(RED, i) for i in range(2)] + [make_crop(BLUE, 9 + i) for i in range(2)])
    out = TeamAssigner(clf).assign(np.zeros((10, 10, 3), np.uint8), sv.Detections.empty())
    assert out.shape == (0,)


def test_resolve_goalkeepers_team():
    players_xy = np.array([[100, 300], [150, 320], [900, 300], [950, 310]], np.float32)
    teams = np.array([0, 0, 1, 1])
    gk = np.array([[20, 300], [1050, 300]], np.float32)
    assert resolve_goalkeepers_team(players_xy, teams, gk).tolist() == [0, 1]


def test_resolve_goalkeepers_team_edge_cases():
    assert resolve_goalkeepers_team(np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2))).shape == (0,)
    assert resolve_goalkeepers_team(np.zeros((0, 2)), np.zeros(0), np.array([[1, 2]])).tolist() == [0]
