"""Ball possession: who holds the ball, and team possession percentages."""

from __future__ import annotations

from collections import Counter

import numpy as np


class PossessionTracker:
    """Assigns the ball to the closest player and accumulates team possession.

    A player holds the ball when the ball center is within ``max_distance_px``
    of their foot point. When nobody holds the ball, possession stays with the
    last team that had it.
    """

    def __init__(self, max_distance_px: float = 70.0) -> None:
        self.max_distance_px = float(max_distance_px)
        self._current_team: int | None = None
        self._frames: Counter[int] = Counter()

    def update(
        self,
        ball_xy: np.ndarray | None,
        players_xy: np.ndarray,
        players_team: np.ndarray,
        tracker_ids: np.ndarray,
    ) -> int | None:
        """Process one frame and return the holder's tracker id (or ``None``)."""
        holder: int | None = None
        players_xy = np.asarray(players_xy, dtype=np.float32).reshape(-1, 2)
        if ball_xy is not None and len(players_xy) > 0:
            ball = np.asarray(ball_xy, dtype=np.float32).reshape(2)
            distances = np.linalg.norm(players_xy - ball, axis=1)
            idx = int(np.argmin(distances))
            if distances[idx] <= self.max_distance_px:
                holder = int(np.asarray(tracker_ids)[idx])
                team = int(np.asarray(players_team)[idx])
                if team >= 0:
                    self._current_team = team
        if self._current_team is not None:
            self._frames[self._current_team] += 1
        return holder

    @property
    def current_team(self) -> int | None:
        return self._current_team

    @property
    def team_possession(self) -> dict[int, float]:
        total = sum(self._frames.values())
        if total == 0:
            return {}
        return {team: 100.0 * n / total for team, n in sorted(self._frames.items())}
