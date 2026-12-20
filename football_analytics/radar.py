"""Top-down "radar" minimap of the pitch, as seen in football-analytics videos."""

from __future__ import annotations

import cv2
import numpy as np

from football_analytics.view_transformer import PitchConfig

PITCH_GREEN = (34, 99, 38)  # BGR, dark green
STRIPE_GREEN = (38, 110, 42)
LINE_WHITE = (240, 240, 240)

# Standard markings, metres.
PENALTY_AREA_DEPTH, PENALTY_AREA_WIDTH = 16.5, 40.32
GOAL_AREA_DEPTH, GOAL_AREA_WIDTH = 5.5, 18.32
PENALTY_SPOT_DIST = 11.0
CENTRE_CIRCLE_RADIUS = 9.15
GOAL_WIDTH, GOAL_DEPTH = 7.32, 1.5


def _to_px(x_m: float, y_m: float, scale: float, padding: int) -> tuple[int, int]:
    return round(padding + x_m * scale), round(padding + y_m * scale)


def draw_pitch(
    pitch: PitchConfig | None = None, scale: float = 6.0, padding: int = 30
) -> np.ndarray:
    """Draw an empty pitch. The x axis runs along the pitch length (left to right)."""
    pitch = pitch or PitchConfig()
    length, width = pitch.length, pitch.width
    w_px = round(length * scale) + 2 * padding
    h_px = round(width * scale) + 2 * padding
    img = np.full((h_px, w_px, 3), PITCH_GREEN, dtype=np.uint8)

    # Mowing stripes.
    n_stripes = 12
    stripe_w = length / n_stripes
    for i in range(0, n_stripes, 2):
        p1 = _to_px(i * stripe_w, 0, scale, padding)
        p2 = _to_px((i + 1) * stripe_w, width, scale, padding)
        cv2.rectangle(img, p1, p2, STRIPE_GREEN, -1)

    thickness = max(1, round(scale / 3))
    aa = cv2.LINE_AA

    def line(a: tuple[float, float], b: tuple[float, float]) -> None:
        cv2.line(img, _to_px(*a, scale, padding), _to_px(*b, scale, padding), LINE_WHITE, thickness, aa)

    def rect(x0: float, y0: float, x1: float, y1: float) -> None:
        line((x0, y0), (x1, y0))
        line((x1, y0), (x1, y1))
        line((x1, y1), (x0, y1))
        line((x0, y1), (x0, y0))

    # Outline and halfway line.
    rect(0, 0, length, width)
    line((length / 2, 0), (length / 2, width))

    # Centre circle and spot.
    centre = _to_px(length / 2, width / 2, scale, padding)
    cv2.circle(img, centre, round(CENTRE_CIRCLE_RADIUS * scale), LINE_WHITE, thickness, aa)
    spot_r = max(2, round(scale * 0.5))
    cv2.circle(img, centre, spot_r, LINE_WHITE, -1, aa)

    mid_y = width / 2
    for side in (0, 1):
        sign = 1 if side == 0 else -1
        x_goal = 0.0 if side == 0 else length
        # Penalty area and goal area.
        rect(
            x_goal, mid_y - PENALTY_AREA_WIDTH / 2,
            x_goal + sign * PENALTY_AREA_DEPTH, mid_y + PENALTY_AREA_WIDTH / 2,
        )
        rect(
            x_goal, mid_y - GOAL_AREA_WIDTH / 2,
            x_goal + sign * GOAL_AREA_DEPTH, mid_y + GOAL_AREA_WIDTH / 2,
        )
        # Goal (drawn outside the pitch).
        rect(
            x_goal, mid_y - GOAL_WIDTH / 2,
            x_goal - sign * GOAL_DEPTH, mid_y + GOAL_WIDTH / 2,
        )
        # Penalty spot and arc ("D").
        spot = _to_px(x_goal + sign * PENALTY_SPOT_DIST, mid_y, scale, padding)
        cv2.circle(img, spot, spot_r, LINE_WHITE, -1, aa)
        # Arc outside the penalty area: half-angle where circle meets the box edge.
        d = PENALTY_AREA_DEPTH - PENALTY_SPOT_DIST
        half = float(np.degrees(np.arccos(d / CENTRE_CIRCLE_RADIUS)))
        start_angle = 0.0 if side == 0 else 180.0
        r = round(CENTRE_CIRCLE_RADIUS * scale)
        cv2.ellipse(img, spot, (r, r), start_angle, -half, half, LINE_WHITE, thickness, aa)

    return img


def draw_radar(
    pitch_img: np.ndarray,
    positions_m: np.ndarray,
    colors_bgr: list[tuple[int, int, int]],
    pitch: PitchConfig | None = None,
    scale: float = 6.0,
    padding: int = 30,
    ball_m: np.ndarray | None = None,
) -> np.ndarray:
    """Draw players (team-colored dots) and the ball on a copy of `pitch_img`."""
    pitch = pitch or PitchConfig()
    radar = pitch_img.copy()
    positions_m = np.asarray(positions_m, dtype=np.float32).reshape(-1, 2)
    radius = max(4, round(scale * 1.5))
    outline = max(1, round(scale / 3))
    h, w = radar.shape[:2]

    for (x, y), color in zip(positions_m, colors_bgr):
        if not np.isfinite([x, y]).all():
            continue
        px, py = _to_px(float(x), float(y), scale, padding)
        px, py = int(np.clip(px, 0, w - 1)), int(np.clip(py, 0, h - 1))
        cv2.circle(radar, (px, py), radius, tuple(int(c) for c in color), -1, cv2.LINE_AA)
        # dark outline: keeps light kits (white, lime) readable on the green pitch
        cv2.circle(radar, (px, py), radius, (20, 20, 20), outline, cv2.LINE_AA)

    if ball_m is not None:
        ball_m = np.asarray(ball_m, dtype=np.float32).reshape(-1)
        if ball_m.size >= 2 and np.isfinite(ball_m[:2]).all():
            px, py = _to_px(float(ball_m[0]), float(ball_m[1]), scale, padding)
            px, py = int(np.clip(px, 0, w - 1)), int(np.clip(py, 0, h - 1))
            r_ball = max(3, round(scale * 0.85))
            cv2.circle(radar, (px, py), r_ball, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(radar, (px, py), r_ball, (0, 0, 0), 1, cv2.LINE_AA)

    return radar


def overlay_radar(
    frame: np.ndarray,
    radar: np.ndarray,
    opacity: float = 0.85,
    position: str = "bottom-center",
    width_ratio: float = 0.35,
) -> np.ndarray:
    """Blend the radar onto a copy of `frame`. Frame size is unchanged.

    `position` is one of: bottom-center, bottom-left, bottom-right,
    top-center, top-left, top-right.
    """
    out = frame.copy()
    fh, fw = out.shape[:2]
    margin = max(4, int(0.02 * min(fh, fw)))

    target_w = max(1, int(fw * width_ratio))
    target_h = max(1, int(radar.shape[0] * target_w / radar.shape[1]))
    max_h, max_w = fh - 2 * margin, fw - 2 * margin
    if target_h > max_h or target_w > max_w:
        k = min(max_h / target_h, max_w / target_w)
        target_w, target_h = max(1, int(target_w * k)), max(1, int(target_h * k))
    small = cv2.resize(radar, (target_w, target_h), interpolation=cv2.INTER_AREA)

    vertical, _, horizontal = position.partition("-")
    if horizontal == "left":
        x0 = margin
    elif horizontal == "right":
        x0 = fw - target_w - margin
    else:
        x0 = (fw - target_w) // 2
    y0 = margin if vertical == "top" else fh - target_h - margin
    x0, y0 = max(0, x0), max(0, y0)

    roi = out[y0 : y0 + target_h, x0 : x0 + target_w]
    small = small[: roi.shape[0], : roi.shape[1]]
    cv2.addWeighted(small, opacity, roi, 1.0 - opacity, 0, dst=roi)
    return out
