"""YOLO detection wrapper that outputs ``sv.Detections`` with internal class ids."""

from __future__ import annotations

import logging

import numpy as np
import supervision as sv

from .constants import NAME_TO_CLASS

logger = logging.getLogger(__name__)


def build_class_map(model_names: dict[int, str]) -> dict[int, int]:
    """Map model class ids to internal ids by name; classes not listed are dropped."""
    class_map: dict[int, int] = {}
    for model_id, name in model_names.items():
        internal = NAME_TO_CLASS.get(str(name).strip().lower())
        if internal is not None:
            class_map[int(model_id)] = internal
    return class_map


def remap_detections(detections: sv.Detections, class_map: dict[int, int]) -> sv.Detections:
    """Keep only mapped classes and rewrite ``class_id`` to internal ids."""
    if len(detections) == 0 or detections.class_id is None:
        return detections[np.zeros(len(detections), dtype=bool)]
    keep = np.array([int(c) in class_map for c in detections.class_id], dtype=bool)
    detections = detections[keep]
    if len(detections):
        detections.class_id = np.array([class_map[int(c)] for c in detections.class_id], dtype=int)
    return detections


class FootballDetector:
    """Runs an Ultralytics YOLO model and returns football-specific detections.

    Works with a plain COCO model (``person`` -> player, ``sports ball`` -> ball)
    and with a model fine-tuned on ball / goalkeeper / player / referee.
    """

    def __init__(
        self,
        model_path: str = "yolov8x.pt",
        conf: float = 0.25,
        imgsz: int = 1280,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO  # imported lazily so tests need no weights

        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.class_map = build_class_map(self.model.names)
        if not self.class_map:
            raise ValueError(f"No usable football classes in model names: {self.model.names}")
        self.is_coco = "person" in {str(n).lower() for n in self.model.names.values()}
        logger.info("Loaded %s (COCO=%s), class map %s", model_path, self.is_coco, self.class_map)

    def _predict(self, frames: list[np.ndarray]):
        return self.model.predict(
            frames,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            classes=sorted(self.class_map),
            verbose=False,
        )

    def detect(self, frame: np.ndarray) -> sv.Detections:
        return self.detect_batch([frame])[0]

    def detect_batch(self, frames: list[np.ndarray]) -> list[sv.Detections]:
        if not frames:
            return []
        results = self._predict(frames)
        return [remap_detections(sv.Detections.from_ultralytics(r), self.class_map) for r in results]
