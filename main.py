"""Command-line entry point.

Example:
    python main.py --source input_videos/match.mp4 --target output_videos/match_annotated.mp4
"""

from __future__ import annotations

import argparse
import json
import logging

from football_analytics.pipeline import load_config, run_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Football match analytics with YOLO")
    p.add_argument("--source", required=True, help="input video path")
    p.add_argument("--target", default="output_videos/output.mp4", help="annotated output video")
    p.add_argument("--config", default="config.yaml", help="YAML config (default: config.yaml)")
    p.add_argument("--model", help="YOLO weights (.pt); overrides config")
    p.add_argument("--device", help="cpu, cuda, cuda:0, mps ...; overrides config")
    p.add_argument("--conf", type=float, help="detection confidence threshold")
    p.add_argument("--max-frames", type=int, help="only process the first N frames")
    p.add_argument("--no-radar", action="store_true", help="disable the top-down radar overlay")
    p.add_argument("--cache", help="save/reuse detections+tracks in this .pkl (skips YOLO on re-runs)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    if args.model:
        cfg.model = args.model
    if args.device:
        cfg.device = args.device
    if args.conf is not None:
        cfg.conf = args.conf
    if args.max_frames is not None:
        cfg.max_frames = args.max_frames
    if args.cache:
        cfg.cache_path = args.cache
    if args.no_radar:
        cfg.radar = False

    summary = run_pipeline(args.source, args.target, cfg)
    summary.pop("distance_m", None)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
