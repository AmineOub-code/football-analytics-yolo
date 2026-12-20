import numpy as np

from football_analytics.radar import draw_pitch, draw_radar, overlay_radar
from football_analytics.view_transformer import PitchConfig


def test_pitch_shape():
    pitch = PitchConfig()
    img = draw_pitch(pitch, scale=6.0, padding=30)
    assert img.shape == ((68 * 6) + 60, (105 * 6) + 60, 3)
    assert img.dtype == np.uint8


def test_draw_radar_returns_copy_with_same_shape():
    pitch_img = draw_pitch()
    positions = np.array([[10, 10], [52.5, 34], [100, 60]], dtype=np.float32)
    colors = [(0, 0, 255), (255, 0, 0), (0, 0, 255)]
    radar = draw_radar(pitch_img, positions, colors, ball_m=np.array([52.5, 34]))
    assert radar.shape == pitch_img.shape
    assert not np.array_equal(radar, pitch_img)
    # Original untouched
    assert np.array_equal(pitch_img, draw_pitch())


def test_draw_radar_handles_empty_and_out_of_pitch():
    pitch_img = draw_pitch()
    radar = draw_radar(pitch_img, np.empty((0, 2)), [], ball_m=None)
    assert np.array_equal(radar, pitch_img)
    radar = draw_radar(pitch_img, np.array([[-50, 500]]), [(0, 0, 255)])
    assert radar.shape == pitch_img.shape


def test_overlay_keeps_frame_size():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    radar = draw_pitch()
    for pos in ("bottom-center", "bottom-left", "top-right"):
        out = overlay_radar(frame, radar, position=pos)
        assert out.shape == frame.shape
        assert out.sum() > 0
    assert frame.sum() == 0  # input untouched


def test_overlay_small_frame():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    out = overlay_radar(frame, draw_pitch(), width_ratio=0.9)
    assert out.shape == frame.shape
