"""Fine-tune a YOLO model on the Roboflow football-players-detection dataset.

Usage:
    export ROBOFLOW_API_KEY=your_key
    python scripts/train.py --model yolov8x.pt --epochs 100 --imgsz 1280 --batch 6
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on a Roboflow football dataset.")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ROBOFLOW_API_KEY"),
        help="Roboflow API key (defaults to the ROBOFLOW_API_KEY env var).",
    )
    parser.add_argument("--workspace", default="roboflow-jvuqo", help="Roboflow workspace.")
    parser.add_argument(
        "--project", default="football-players-detection-3zvbc", help="Roboflow project."
    )
    parser.add_argument("--version", type=int, default=1, help="Dataset version.")
    parser.add_argument("--model", default="yolov8x.pt", help="Base YOLO weights.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--device", default=None, help="cpu, cuda, 0, mps... (auto if omitted)")
    parser.add_argument("--data-dir", default="datasets", help="Where to download the dataset.")
    return parser.parse_args()


def download_dataset(args: argparse.Namespace) -> Path:
    """Download the dataset in YOLO format and return the path to data.yaml."""
    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("The 'roboflow' package is required: pip install roboflow")

    if not args.api_key:
        sys.exit("Missing Roboflow API key: pass --api-key or set ROBOFLOW_API_KEY.")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    previous_cwd = Path.cwd()
    os.chdir(data_dir)
    try:
        rf = Roboflow(api_key=args.api_key)
        project = rf.workspace(args.workspace).project(args.project)
        dataset = project.version(args.version).download("yolov8")
    finally:
        os.chdir(previous_cwd)

    location = Path(dataset.location)
    if not location.is_absolute():
        location = data_dir / location
    data_yaml = location / "data.yaml"
    if not data_yaml.exists():
        sys.exit(f"data.yaml not found in {location}")
    return data_yaml.resolve()


def main() -> None:
    args = parse_args()
    data_yaml = download_dataset(args)
    print(f"Dataset ready: {data_yaml}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "plots": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device
    model.train(**train_kwargs)

    save_dir = Path(model.trainer.save_dir) if getattr(model, "trainer", None) else Path("runs/detect")
    best = save_dir / "weights" / "best.pt"
    print(f"Training finished. Best weights: {best}")
    print(f"Run: python main.py --source input.mp4 --target output.mp4 --model {best}")


if __name__ == "__main__":
    main()
