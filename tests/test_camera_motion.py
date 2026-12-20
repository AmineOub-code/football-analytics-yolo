import cv2
import numpy as np

from football_analytics.camera_motion import CameraMotionEstimator


def _pitch_texture(h: int = 360, w: int = 640, seed: int = 0) -> np.ndarray:
    """Green pitch with mowing stripes, white lines and grass noise (trackable features)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (40, 130, 40), np.uint8)
    for x in range(0, w, 80):
        img[:, x:x + 40] = (45, 150, 45)
    noise = rng.integers(-25, 25, (h, w, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.line(img, (w // 2, 0), (w // 2, h), (255, 255, 255), 3)
    cv2.circle(img, (w // 2, h // 2), 70, (255, 255, 255), 3)
    cv2.rectangle(img, (20, 100), (140, 260), (255, 255, 255), 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_identity_on_first_frame():
    est = CameraMotionEstimator()
    m = est.update(_pitch_texture())
    assert np.allclose(m, np.eye(3))


def test_recovers_camera_pan():
    big = _pitch_texture(400, 720)
    est = CameraMotionEstimator(scale=1.0)
    dx, dy = 14, 6
    est.update(big[20:380, 20:660].copy())
    # camera pans right/down: content moves left/up by (dx, dy)
    m = est.update(big[20 + dy:380 + dy, 20 + dx:660 + dx].copy())
    p_now = np.array([[100.0, 100.0], [500.0, 300.0]], np.float32)
    p_first = CameraMotionEstimator.apply(m, p_now)
    assert np.allclose(p_first - p_now, [[dx, dy], [dx, dy]], atol=1.0)


def test_players_are_masked_and_empty_points():
    est = CameraMotionEstimator()
    frame = _pitch_texture()
    est.update(frame, np.array([[100, 100, 130, 180]], np.float32))
    m = est.update(frame, np.array([[105, 100, 135, 180]], np.float32))
    assert np.allclose(m, np.eye(3), atol=1e-2)
    assert CameraMotionEstimator.apply(m, np.zeros((0, 2))).shape == (0, 2)
