import numpy as np

from football_analytics.ball import interpolate_ball_positions, remove_ball_outliers


def box(x, y, s=10):
    return np.array([x, y, x + s, y + s], dtype=np.float32)


def test_interpolates_short_gap():
    out = interpolate_ball_positions([box(0, 0), None, None, box(30, 60)], max_gap=5)
    assert all(b is not None for b in out)
    np.testing.assert_allclose(out[1], box(10, 20))
    np.testing.assert_allclose(out[2], box(20, 40))


def test_long_gap_left_none():
    boxes = [box(0, 0)] + [None] * 5 + [box(60, 0)]
    out = interpolate_ball_positions(boxes, max_gap=3)
    assert all(b is None for b in out[1:6])
    assert out[0] is not None and out[6] is not None


def test_leading_and_trailing_none():
    out = interpolate_ball_positions([None, box(0, 0), None, box(20, 0), None])
    assert out[0] is None and out[-1] is None
    np.testing.assert_allclose(out[2], box(10, 0))


def test_all_none_and_empty():
    assert interpolate_ball_positions([None, None, None]) == [None, None, None]
    assert interpolate_ball_positions([]) == []


def test_interpolation_does_not_mutate_input():
    boxes = [box(0, 0), None, box(20, 0)]
    interpolate_ball_positions(boxes)
    assert boxes[1] is None


def test_outlier_removed():
    boxes = [box(0, 0), box(5, 0), box(900, 900), box(10, 0)]
    out = remove_ball_outliers(boxes, max_jump_px=50)
    assert out[2] is None
    assert out[0] is not None and out[1] is not None and out[3] is not None


def test_outlier_threshold_grows_with_gap():
    boxes = [box(0, 0), None, None, box(120, 0)]
    out = remove_ball_outliers(boxes, max_jump_px=50)
    assert out[3] is not None  # 120 px over 3 frames is allowed (150 px)


def test_outliers_then_interpolate():
    boxes = [box(0, 0), box(800, 800), box(20, 0)]
    out = interpolate_ball_positions(remove_ball_outliers(boxes, max_jump_px=50))
    np.testing.assert_allclose(out[1], box(10, 0))
