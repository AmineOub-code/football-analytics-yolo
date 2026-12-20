"""Unsupervised team assignment from jersey colours.

Pipeline:
1. Crop each player box and keep the upper half (the shirt).
2. Split the crop's pixels into two colour clusters; the cluster that owns
   most of the four corners is the background (grass), the other is the jersey.
3. Cluster all jersey colours (in Lab space) into ``n_teams`` groups.
4. Smooth predictions over time with a per-tracker-id majority vote.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict

import cv2
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)

_CROP_WIDTH = 32
_KMEANS_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)


def get_crops(frame: np.ndarray, detections: sv.Detections) -> list[np.ndarray]:
    """Return one crop per detection (same order). Boxes are clipped to the frame."""
    h, w = frame.shape[:2]
    crops: list[np.ndarray] = []
    for x1, y1, x2, y2 in detections.xyxy.astype(int):
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        crops.append(frame[y1:y2, x1:x2])
    return crops


def extract_jersey_color(crop: np.ndarray) -> np.ndarray:
    """Dominant jersey colour (BGR, float32, shape (3,)) of a player crop."""
    if crop is None or crop.size == 0:
        return np.zeros(3, dtype=np.float32)

    top = crop[: max(1, crop.shape[0] // 2)]
    h, w = top.shape[:2]
    if w > _CROP_WIDTH:
        new_h = max(1, round(h * _CROP_WIDTH / w))
        top = cv2.resize(top, (_CROP_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        h, w = top.shape[:2]

    pixels = top.reshape(-1, 3).astype(np.float32)
    if len(pixels) < 2 or np.allclose(pixels, pixels[0]):
        return pixels.mean(axis=0).astype(np.float32)

    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(
        pixels, 2, None, _KMEANS_CRITERIA, 2, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(h, w)
    corners = [labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1]]
    background = Counter(corners).most_common(1)[0][0]
    return centers[1 - background].astype(np.float32)


def _to_lab(colors_bgr: np.ndarray) -> np.ndarray:
    img = np.clip(colors_bgr, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


class TeamClassifier:
    """Cluster jersey colours into ``n_teams`` teams."""

    def __init__(self, n_teams: int = 2, random_state: int = 0) -> None:
        self.n_teams = n_teams
        self.random_state = random_state
        self._kmeans: KMeans | None = None
        self._team_colors: list[tuple[int, int, int]] = []

    def fit(self, crops: list[np.ndarray]) -> TeamClassifier:
        colors = np.array([extract_jersey_color(c) for c in crops], dtype=np.float32)
        if len(colors) < self.n_teams:
            raise ValueError(
                f"Need at least {self.n_teams} player crops to fit, got {len(colors)}"
            )
        self._kmeans = KMeans(
            n_clusters=self.n_teams, n_init=10, random_state=self.random_state
        ).fit(_to_lab(colors))
        labels = self._kmeans.labels_
        self._team_colors = []
        for team in range(self.n_teams):
            members = colors[labels == team]
            mean = members.mean(axis=0) if len(members) else np.zeros(3)
            self._team_colors.append(tuple(round(v) for v in mean))
        logger.info("Team colours (BGR): %s", self._team_colors)
        return self

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if self._kmeans is None:
            raise RuntimeError("TeamClassifier.fit must be called before predict")
        if len(crops) == 0:
            return np.empty(0, dtype=int)
        colors = np.array([extract_jersey_color(c) for c in crops], dtype=np.float32)
        return self._kmeans.predict(_to_lab(colors)).astype(int)

    @property
    def team_colors(self) -> list[tuple[int, int, int]]:
        return list(self._team_colors)


class TeamAssigner:
    """Stable team per tracker id via majority vote over time."""

    def __init__(self, classifier: TeamClassifier) -> None:
        self.classifier = classifier
        self._votes: dict[int, Counter] = defaultdict(Counter)

    def assign(self, frame: np.ndarray, players: sv.Detections) -> np.ndarray:
        if len(players) == 0:
            return np.empty(0, dtype=int)
        preds = self.classifier.predict(get_crops(frame, players))
        if players.tracker_id is None:
            return preds
        teams = np.empty(len(preds), dtype=int)
        for i, (tid, team) in enumerate(zip(players.tracker_id, preds)):
            votes = self._votes[int(tid)]
            votes[int(team)] += 1
            teams[i] = votes.most_common(1)[0][0]
        return teams

    def reset(self) -> None:
        self._votes.clear()


def resolve_goalkeepers_team(
    players_xy: np.ndarray, players_team: np.ndarray, goalkeepers_xy: np.ndarray
) -> np.ndarray:
    """Assign each goalkeeper to the team whose player centroid is nearest."""
    goalkeepers_xy = np.asarray(goalkeepers_xy, dtype=np.float32).reshape(-1, 2)
    if len(goalkeepers_xy) == 0:
        return np.empty(0, dtype=int)
    players_xy = np.asarray(players_xy, dtype=np.float32).reshape(-1, 2)
    players_team = np.asarray(players_team).reshape(-1)
    teams = [t for t in np.unique(players_team) if t >= 0]
    if not teams:
        return np.zeros(len(goalkeepers_xy), dtype=int)
    centroids = np.stack([players_xy[players_team == t].mean(axis=0) for t in teams])
    dists = np.linalg.norm(goalkeepers_xy[:, None, :] - centroids[None, :, :], axis=2)
    return np.asarray(teams, dtype=int)[dists.argmin(axis=1)]
