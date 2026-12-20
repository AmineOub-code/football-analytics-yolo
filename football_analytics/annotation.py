"""Broadcast-style frame drawing with plain OpenCV."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .constants import GOALKEEPER, REFEREE

Color = tuple[int, int, int]

HOLDER_COLOR: Color = (0, 0, 255)
BALL_COLOR: Color = (0, 255, 0)


def _text_color(bg: Color) -> Color:
    b, g, r = bg
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else (255, 255, 255)


def draw_ellipse(frame: np.ndarray, box: np.ndarray, color: Color, label: str | None = None) -> None:
    x1, _, x2, y2 = box.astype(int)
    xc, width = (x1 + x2) // 2, max(x2 - x1, 8)
    cv2.ellipse(
        frame, (xc, y2), (width // 2, max(int(0.35 * width / 2), 3)),
        0.0, -45, 235, color, 2, cv2.LINE_AA,
    )
    if label:
        scale = 0.45 * max(frame.shape[1] / 1280.0, 0.8)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        rx1, ry1 = xc - tw // 2 - 4, y2 + 6
        cv2.rectangle(frame, (rx1, ry1), (rx1 + tw + 8, ry1 + th + 6), color, cv2.FILLED)
        cv2.putText(frame, label, (rx1 + 4, ry1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, _text_color(color), 1, cv2.LINE_AA)


def draw_triangle(frame: np.ndarray, box: np.ndarray, color: Color, size: int = 10) -> None:
    x1, y1, x2, _ = box.astype(int)
    xc = (x1 + x2) // 2
    pts = np.array([[xc, y1 - 4], [xc - size, y1 - 4 - 2 * size], [xc + size, y1 - 4 - 2 * size]], np.int32)
    cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)


def draw_possession(frame: np.ndarray, possession: dict[int, float], team_colors: list[Color]) -> None:
    """Dark semi-transparent panel, readable whatever the jersey colours are.

    Every known team gets a row (0% included), scaled to the frame width.
    """
    teams = sorted(set(range(len(team_colors))) | set(possession))
    if not possession or not teams:
        return
    s = max(frame.shape[1] / 1280.0, 0.6)  # scale factor: 1.0 at 720p, 1.5 at 1080p
    x, y, w, row = int(20 * s), int(20 * s), int(260 * s), int(34 * s)
    h = min(int(40 * s) + row * len(teams), frame.shape[0] - y)
    w = min(w, frame.shape[1] - x)
    roi = frame[y:y + h, x:x + w]
    cv2.addWeighted(np.zeros_like(roi), 0.65, roi, 0.35, 0, dst=roi)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "BALL POSSESSION", (x + int(12 * s), y + int(26 * s)), font,
                0.55 * s, (255, 255, 255), max(int(1.5 * s), 1), cv2.LINE_AA)
    bar_x, bar_w = x + int(110 * s), w - int(124 * s)
    for i, team in enumerate(teams):
        yy = y + int(40 * s) + i * row
        color = team_colors[team] if 0 <= team < len(team_colors) else (128, 128, 128)
        pct = possession.get(team, 0.0)
        cv2.circle(frame, (x + int(20 * s), yy + int(10 * s)), int(8 * s), color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, (x + int(20 * s), yy + int(10 * s)), int(8 * s), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"T{team + 1} {pct:3.0f}%", (x + int(34 * s), yy + int(16 * s)), font,
                    0.5 * s, (255, 255, 255), max(int(s), 1), cv2.LINE_AA)
        cv2.rectangle(frame, (bar_x, yy + int(4 * s)), (bar_x + bar_w, yy + int(16 * s)), (90, 90, 90), cv2.FILLED)
        fill = int(bar_w * pct / 100.0)
        if fill > 0:
            cv2.rectangle(frame, (bar_x, yy + int(4 * s)), (bar_x + fill, yy + int(16 * s)), color, cv2.FILLED)


class FrameAnnotator:
    """Draws players, referees, ball, ball holder and the possession box."""

    def __init__(
        self,
        team_colors: list[Color],
        referee_color: Color = (0, 215, 255),
        goalkeeper_color: Color | None = None,
    ) -> None:
        self.team_colors = [tuple(int(c) for c in col) for col in team_colors]
        self.referee_color = referee_color
        self.goalkeeper_color = goalkeeper_color

    def _color_for(self, class_id: int, team: int) -> Color:
        if class_id == REFEREE or team < 0:
            return self.referee_color
        if class_id == GOALKEEPER and self.goalkeeper_color is not None:
            return self.goalkeeper_color
        return self.team_colors[team] if team < len(self.team_colors) else self.referee_color

    def annotate(
        self,
        frame: np.ndarray,
        people: sv.Detections,
        people_team: np.ndarray,
        ball_box: np.ndarray | None,
        holder_id: int | None,
        speeds: dict[int, float] | None = None,
        possession: dict[int, float] | None = None,
    ) -> np.ndarray:
        out = frame.copy()
        speeds = speeds or {}
        n = len(people)
        class_ids = people.class_id if people.class_id is not None else np.zeros(n, int)
        ids = people.tracker_id if people.tracker_id is not None else np.full(n, -1)
        teams = np.asarray(people_team, dtype=int) if len(people_team) == n else np.full(n, -1)

        for box, cls, tid, team in zip(people.xyxy, class_ids, ids, teams):
            color = self._color_for(int(cls), int(team))
            label = None
            if int(cls) != REFEREE and int(tid) >= 0:
                label = f"#{int(tid)}"
                if int(tid) in speeds:
                    label += f" {speeds[int(tid)]:.0f}km/h"
            draw_ellipse(out, box, color, label)
            if holder_id is not None and int(tid) == int(holder_id):
                draw_triangle(out, box, HOLDER_COLOR)

        if ball_box is not None:
            draw_triangle(out, np.asarray(ball_box, dtype=float), BALL_COLOR, size=8)

        draw_possession(out, possession or {}, self.team_colors)
        return out
