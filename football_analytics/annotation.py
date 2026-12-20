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
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        rx1, ry1 = xc - tw // 2 - 4, y2 + 6
        cv2.rectangle(frame, (rx1, ry1), (rx1 + tw + 8, ry1 + th + 6), color, cv2.FILLED)
        cv2.putText(frame, label, (rx1 + 4, ry1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, _text_color(color), 1, cv2.LINE_AA)


def draw_triangle(frame: np.ndarray, box: np.ndarray, color: Color, size: int = 10) -> None:
    x1, y1, x2, _ = box.astype(int)
    xc = (x1 + x2) // 2
    pts = np.array([[xc, y1 - 4], [xc - size, y1 - 4 - 2 * size], [xc + size, y1 - 4 - 2 * size]], np.int32)
    cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)


def draw_possession(frame: np.ndarray, possession: dict[int, float], team_colors: list[Color]) -> None:
    if not possession:
        return
    x, y, w, row = 20, 20, 250, 36
    h = 38 + row * len(possession)
    roi = frame[y:y + h, x:x + w]
    white = np.full_like(roi, 255)
    cv2.addWeighted(white, 0.7, roi, 0.3, 0, dst=roi)
    cv2.putText(frame, "Ball possession", (x + 10, y + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 2, cv2.LINE_AA)
    for i, team in enumerate(sorted(possession)):
        yy = y + 34 + i * row
        color = team_colors[team] if 0 <= team < len(team_colors) else (128, 128, 128)
        pct = possession[team]
        cv2.rectangle(frame, (x + 10, yy + 4), (x + 30, yy + 30), color, cv2.FILLED)
        cv2.putText(frame, f"Team {team + 1}: {pct:.0f}%", (x + 40, yy + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        bar = int((w - 50) * pct / 100.0)
        cv2.rectangle(frame, (x + 40, yy + 22), (x + 40 + bar, yy + 30), color, cv2.FILLED)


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
