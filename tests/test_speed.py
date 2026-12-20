import numpy as np
import pytest

from football_analytics.speed import SpeedEstimator

FPS = 25.0


def run_constant(est, tid, speed_ms, frames, start=(0.0, 0.0)):
    out = None
    for f in range(frames):
        pos = np.array([[start[0] + speed_ms * f / FPS, start[1]]])
        out = est.update(np.array([tid]), pos)
    return out


def test_constant_speed_5ms_is_18kmh():
    est = SpeedEstimator(fps=FPS, window=5)
    speeds, dist = run_constant(est, 7, 5.0, 50)
    assert speeds[0] == pytest.approx(18.0, abs=0.01)
    # 49 steps of 0.2 m
    assert dist[0] == pytest.approx(49 * 5.0 / FPS, abs=1e-3)


def test_distance_accumulates():
    est = SpeedEstimator(fps=FPS)
    _, d1 = run_constant(est, 1, 4.0, 25)
    for f in range(25, 50):
        _, d2 = est.update(np.array([1]), np.array([[4.0 * f / FPS, 0.0]]))
    assert d2[0] > d1[0]
    assert d2[0] == pytest.approx(49 * 4.0 / FPS, abs=1e-3)


def test_outlier_jump_is_clamped():
    est = SpeedEstimator(fps=FPS, window=5, max_speed_kmh=40)
    speeds, dist = run_constant(est, 3, 5.0, 20)
    before_speed, before_dist = speeds[0], dist[0]
    # Teleport 30 m in one frame (= 2700 km/h).
    last_x = 5.0 * 19 / FPS
    speeds, dist = est.update(np.array([3]), np.array([[last_x + 30.0, 0.0]]))
    assert speeds[0] == pytest.approx(before_speed)
    assert dist[0] == pytest.approx(before_dist)
    assert speeds[0] <= 40


def test_ids_appearing_and_disappearing():
    est = SpeedEstimator(fps=FPS, window=5)
    # Frame 0: only id 1; new id has speed 0.
    s, d = est.update(np.array([1]), np.array([[0.0, 0.0]]))
    assert s.tolist() == [0.0] and d.tolist() == [0.0]
    # Frames 1..9: ids 1 and 2 moving at 5 m/s.
    for f in range(1, 10):
        x = 5.0 * f / FPS
        s, d = est.update(np.array([1, 2]), np.array([[x, 0.0], [x, 10.0]]))
    assert s[0] == pytest.approx(18.0, abs=0.01)
    assert s[1] == pytest.approx(18.0, abs=0.01)
    # Id 1 disappears for a long time, id 2 keeps going.
    for f in range(10, 40):
        s, d = est.update(np.array([2]), np.array([[5.0 * f / FPS, 10.0]]))
    assert s.shape == (1,)
    # Id 1 reappears far away: no distance added for the gap.
    dist_before = 9 * 5.0 / FPS
    s, d = est.update(np.array([1]), np.array([[50.0, 30.0]]))
    assert d[0] == pytest.approx(dist_before, abs=1e-3)


def test_empty_frame():
    est = SpeedEstimator(fps=FPS)
    s, d = est.update(np.array([], dtype=int), np.empty((0, 2)))
    assert s.shape == (0,) and d.shape == (0,)
