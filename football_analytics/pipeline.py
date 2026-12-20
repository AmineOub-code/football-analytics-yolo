"""End-to-end match analysis: detect -> track -> teams -> ball -> possession -> speed -> radar.

Two passes over the video:
1. detection + tracking on every frame (only detections are kept in memory), crops
   sampled for the team classifier;
2. re-read the video, assign teams, clean the ball trajectory, compute possession,
   speed and the radar view, and write the annotated video.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
import yaml

from .annotation import FrameAnnotator
from .ball import interpolate_ball_positions, remove_ball_outliers
from .camera_motion import CameraMotionEstimator
from .constants import GOALKEEPER, PLAYER, REFEREE
from .detection import FootballDetector
from .possession import PossessionTracker
from .radar import draw_pitch, draw_radar, overlay_radar
from .speed import SpeedEstimator
from .team_classifier import (
    TeamAssigner,
    TeamClassifier,
    get_crops,
    resolve_goalkeepers_team,
)
from .tracking import PlayerTracker
from .view_transformer import PitchConfig, ViewTransformer

logger = logging.getLogger(__name__)

DEFAULT_TEAM_COLORS = [(255, 120, 0), (60, 60, 230)]  # BGR fallback if teams can't be fitted
REFEREE_COLOR = (0, 215, 255)


@dataclass
class PipelineConfig:
    model: str = "yolov8x.pt"
    conf: float = 0.25
    imgsz: int = 1280
    device: str | None = None
    batch_size: int = 8
    max_frames: int | None = None
    team_sample_stride: int = 10
    ball_max_gap: int = 20
    ball_max_jump_px: float = 150.0
    possession_max_distance_px: float = 70.0
    speed_window: int = 5
    radar: bool = True
    pitch: PitchConfig = field(default_factory=PitchConfig)
    pitch_corners_px: list[list[float]] | None = None
    pitch_corners_m: list[list[float]] | None = None
    camera_motion: bool = True  # compensate pan/zoom of broadcast cameras
    cache_path: str | None = None  # pickle of pass-1 tracks, reused if it exists

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        data = dict(data or {})
        pitch = data.pop("pitch", None) or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        unknown = set(data) - set(known)
        if unknown:
            logger.warning("Ignoring unknown config keys: %s", sorted(unknown))
        return cls(pitch=PitchConfig(**pitch), **known)


def load_config(path: str | Path | None) -> PipelineConfig:
    if path is None:
        return PipelineConfig()
    with open(path, encoding="utf-8") as f:
        return PipelineConfig.from_dict(yaml.safe_load(f) or {})


def iter_frames(source: str, max_frames: int | None = None) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")
    count = 0
    try:
        while max_frames is None or count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            yield frame
    finally:
        cap.release()


def video_info(source: str) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return float(fps), w, h, n


def _to_metres(
    points: np.ndarray, transformer: ViewTransformer, to_first: np.ndarray | None
) -> np.ndarray:
    """Current-frame pixels -> (camera-motion compensated) frame-0 pixels -> pitch metres."""
    if to_first is not None:
        points = CameraMotionEstimator.apply(to_first, points)
    return transformer.transform_points(points)


def build_view_transformer(cfg: PipelineConfig) -> ViewTransformer | None:
    if not cfg.pitch_corners_px:
        return None
    source = np.asarray(cfg.pitch_corners_px, dtype=np.float32)
    if cfg.pitch_corners_m:
        target = np.asarray(cfg.pitch_corners_m, dtype=np.float32)
    else:  # default: the 4 corners of the full pitch
        L, W = cfg.pitch.length, cfg.pitch.width
        target = np.array([[0, 0], [L, 0], [L, W], [0, W]], dtype=np.float32)
    return ViewTransformer(source, target)


def _batched(it: Iterator[np.ndarray], size: int) -> Iterator[list[np.ndarray]]:
    batch: list[np.ndarray] = []
    for item in it:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def assign_teams(
    frame: np.ndarray, people: sv.Detections, assigner: TeamAssigner | None
) -> np.ndarray:
    """Team per tracked person: 0/1 for players and goalkeepers, -1 for referees."""
    teams = np.full(len(people), -1, dtype=int)
    if len(people) == 0 or assigner is None:
        if assigner is None and len(people):
            teams[people.class_id != REFEREE] = 0
        return teams
    player_mask = people.class_id == PLAYER
    gk_mask = people.class_id == GOALKEEPER
    if player_mask.any():
        teams[player_mask] = assigner.assign(frame, people[player_mask])
    if gk_mask.any():
        if player_mask.any():
            feet = people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            teams[gk_mask] = resolve_goalkeepers_team(feet[player_mask], teams[player_mask], feet[gk_mask])
        else:
            teams[gk_mask] = 0
    return teams


def run_pipeline(
    source: str,
    target: str,
    cfg: PipelineConfig | None = None,
    detector: FootballDetector | None = None,
) -> dict[str, Any]:
    """Analyse ``source`` and write the annotated video to ``target``. Returns a summary."""
    cfg = cfg or PipelineConfig()
    fps, width, height, n_total = video_info(source)
    logger.info("Video %s: %dx%d @ %.1f fps, %d frames", source, width, height, fps, n_total)

    # ---- Pass 1: detection + tracking (or reload from cache) ---------------------------
    tracks: list[sv.Detections] = []
    raw_balls: list[np.ndarray | None] = []
    crops: list[np.ndarray] = []
    cache = Path(cfg.cache_path) if cfg.cache_path else None
    if cache is not None and cache.exists():
        with cache.open("rb") as fh:
            tracks, raw_balls = pickle.load(fh)
        logger.info("Loaded %d frames of tracks from cache %s", len(tracks), cache)
        for idx, frame in enumerate(iter_frames(source, len(tracks))):
            people = tracks[idx]
            if idx % cfg.team_sample_stride == 0 and len(people):
                crops.extend(get_crops(frame, people[people.class_id == PLAYER]))
    else:
        detector = detector or FootballDetector(cfg.model, cfg.conf, cfg.imgsz, cfg.device)
        tracker = PlayerTracker(frame_rate=round(fps))
        idx = 0
        for batch in _batched(iter_frames(source, cfg.max_frames), cfg.batch_size):
            for frame, dets in zip(batch, detector.detect_batch(batch)):
                people, ball = tracker.update(dets)
                tracks.append(people)
                raw_balls.append(ball.xyxy[0].astype(np.float32) if len(ball) else None)
                if idx % cfg.team_sample_stride == 0 and len(people):
                    crops.extend(get_crops(frame, people[people.class_id == PLAYER]))
                idx += 1
            if idx % 100 < cfg.batch_size:
                logger.info("Pass 1: %d frames", idx)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.open("wb") as fh:
                pickle.dump((tracks, raw_balls), fh)
            logger.info("Saved tracks to cache %s", cache)
    n_frames = len(tracks)
    if n_frames == 0:
        raise RuntimeError("No frames read from video")

    # ---- Team classifier ---------------------------------------------------------------
    assigner: TeamAssigner | None = None
    team_colors = list(DEFAULT_TEAM_COLORS)
    try:
        if len(crops) >= 2:
            classifier = TeamClassifier(n_teams=2).fit(crops)
            assigner = TeamAssigner(classifier)
            team_colors = [tuple(int(c) for c in col) for col in classifier.team_colors]
        else:
            logger.warning("Not enough player crops (%d) to fit teams", len(crops))
    except Exception:  # degrade gracefully, the video is still useful
        logger.exception("Team classifier failed; all players drawn in one colour")

    # ---- Ball trajectory ---------------------------------------------------------------
    balls = interpolate_ball_positions(
        remove_ball_outliers(raw_balls, max_jump_px=cfg.ball_max_jump_px), max_gap=cfg.ball_max_gap
    )

    # ---- Pass 2: analytics + rendering -------------------------------------------------
    transformer = build_view_transformer(cfg)
    speed_estimator = SpeedEstimator(fps=fps, window=cfg.speed_window) if transformer else None
    camera = CameraMotionEstimator() if (transformer is not None and cfg.camera_motion) else None
    possession = PossessionTracker(max_distance_px=cfg.possession_max_distance_px)
    annotator = FrameAnnotator(team_colors, referee_color=REFEREE_COLOR)
    radar_scale, radar_pad = 6.0, 30
    pitch_img = draw_pitch(cfg.pitch, radar_scale, radar_pad) if (cfg.radar and transformer) else None

    Path(target).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video: {target}")

    total_distance: dict[int, float] = {}
    try:
        for i, frame in enumerate(iter_frames(source, n_frames)):
            people = tracks[i]
            teams = assign_teams(frame, people, assigner)
            ball_box = balls[i]
            ball_xy = None
            if ball_box is not None:
                ball_xy = np.array([(ball_box[0] + ball_box[2]) / 2, (ball_box[1] + ball_box[3]) / 2], np.float32)

            on_field = (people.class_id != REFEREE) if len(people) else np.zeros(0, bool)
            feet = (people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER).astype(np.float32)
                    if len(people) else np.zeros((0, 2), np.float32))
            ids = people.tracker_id if len(people) else np.zeros(0, int)

            holder = possession.update(ball_xy, feet[on_field], teams[on_field], ids[on_field])

            speeds: dict[int, float] = {}
            to_first = (camera.update(frame, people.xyxy if len(people) else None)
                        if camera is not None else None)
            feet_m = _to_metres(feet, transformer, to_first) if transformer is not None else None
            if speed_estimator is not None and feet_m is not None and on_field.any():
                kmh, dist = speed_estimator.update(ids[on_field], feet_m[on_field])
                speeds = {int(t): float(s) for t, s in zip(ids[on_field], kmh)}
                total_distance.update({int(t): float(d) for t, d in zip(ids[on_field], dist)})

            out = annotator.annotate(frame, people, teams, ball_box, holder, speeds,
                                     possession.team_possession)
            if pitch_img is not None and feet_m is not None:
                colors = [team_colors[t] if t >= 0 else REFEREE_COLOR for t in teams]
                ball_m = _to_metres(ball_xy[None], transformer, to_first)[0] if ball_xy is not None else None
                radar = draw_radar(pitch_img, feet_m, colors, cfg.pitch, radar_scale, radar_pad, ball_m)
                out = overlay_radar(out, radar)
            writer.write(out)
            if (i + 1) % 100 == 0:
                logger.info("Pass 2: %d/%d frames", i + 1, n_frames)
    finally:
        writer.release()

    summary = {
        "frames": n_frames,
        "fps": fps,
        "team_colors_bgr": team_colors,
        "possession_pct": possession.team_possession,
        "ball_detected_frames": int(sum(b is not None for b in raw_balls)),
        "ball_frames_after_interpolation": int(sum(b is not None for b in balls)),
        "distance_m": total_distance,
        "output": str(target),
    }
    logger.info("Done: %s", {k: v for k, v in summary.items() if k != "distance_m"})
    return summary
