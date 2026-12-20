# ⚽ Football Analytics with YOLO

**Turn raw football broadcast footage into tactical insights: player tracking, team detection, ball possession, speed and a live 2D radar, all from a single video.**

<!--
  TODO: record a short demo (10–15 s) and save it as assets/demo.gif
  e.g. ffmpeg -ss 00:00:05 -t 12 -i output.mp4 -vf "fps=12,scale=960:-1:flags=lanczos" assets/demo.gif
-->
![Demo](assets/demo.gif)

---

## Features

- **Object detection**: players, goalkeepers, referees and the ball, using [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Works out of the box with COCO weights and gets better with a fine-tuned football model.
- **Multi-object tracking**: [ByteTrack](https://arxiv.org/abs/2110.06864) (via `supervision`) gives every player a persistent ID across frames.
- **Unsupervised team assignment**: jersey colours are extracted with per-crop KMeans (background removal), then clustered into 2 teams. Labels are no longer needed, and a per-ID majority vote keeps team assignment stable.
- **Goalkeeper resolution**: each goalkeeper goes to the team whose players' centroid is nearest.
- **Ball interpolation**: outlier rejection plus linear interpolation fill missed detections (motion blur, occlusions).
- **Ball possession**: the nearest player within a distance threshold holds the ball, and possession % is tracked live for each team.
- **Speed & distance**: a homography (pixels → metres) estimates each player's speed (km/h) and total distance covered.
- **2D radar minimap**: a top-down view of the pitch with players coloured by team, overlaid on the video.

## Architecture

```mermaid
flowchart LR
    A[Input video] --> B[YOLO detector<br/>players · GK · referees · ball]
    B --> C[ByteTrack<br/>persistent IDs]
    B --> D[Ball filter<br/>outliers + interpolation]
    C --> E[Team classifier<br/>jersey colour KMeans]
    E --> F[Possession tracker]
    D --> F
    C --> G[Homography<br/>pixels → metres]
    G --> H[Speed & distance]
    G --> I[2D radar]
    E --> J[Frame annotator]
    F --> J
    H --> J
    I --> J
    J --> K[Annotated output video]
```

The pipeline runs in **two passes**:
1. **Analysis**: detect and track every frame, sample player crops to fit the team classifier, then clean the ball trajectory.
2. **Rendering**: assign teams, compute possession, speed and radar, then annotate and write the output video.

## Quickstart

```bash
git clone https://github.com/<your-username>/football-analytics-yolo.git
cd football-analytics-yolo
pip install -r requirements.txt

python main.py --source input.mp4 --target output.mp4
```

Useful options:

| Flag | Description | Default |
|------|-------------|---------|
| `--model` | YOLO weights (COCO or fine-tuned) | `yolov8x.pt` |
| `--config` | Configuration file | `config.yaml` |
| `--device` | `cpu`, `cuda`, `mps`… | auto |
| `--conf` | Detection confidence threshold | `0.25` |
| `--max-frames` | Process only the first N frames | all |
| `--no-radar` | Disable the radar overlay | off |

> 💡 A GPU is strongly recommended. On CPU, use `--max-frames` and a lighter model (`yolov8n.pt`) for quick tests.

## Using a fine-tuned model

COCO weights only know `person` and `sports ball`. For much better results (and separate goalkeeper and referee classes), fine-tune YOLO on the Roboflow [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) dataset:

```bash
pip install roboflow
export ROBOFLOW_API_KEY=your_key_here

python scripts/train.py --model yolov8x.pt --epochs 100 --imgsz 1280 --batch 6
```

When training finishes, the script prints the path to `best.pt`. Use it like this:

```bash
python main.py --source input.mp4 --target output.mp4 --model runs/detect/train/weights/best.pt
```

## Sample videos

Good test footage comes from the **DFL – Bundesliga Data Shootout** competition on Kaggle (wide-angle broadcast clips):
<https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/data>

Download one or two `.mp4` clips (a Kaggle account is required) and put them in the project folder. Videos are git-ignored.

## Pitch calibration (speed, distance & radar)

Speed, distance and the radar need a mapping from image pixels to pitch metres. Pick **4 points in the image** that form a known rectangle on the pitch (penalty box corners, for example) and set them in `config.yaml`:

```yaml
pitch:
  length: 105
  width: 68

# Pixel coordinates in the video frame: top-left, top-right, bottom-right, bottom-left
pitch_corners_px:
  - [110, 1035]
  - [265, 275]
  - [910, 260]
  - [1640, 915]

# The same 4 points in metres on the pitch
pitch_corners_m:
  - [0, 68]
  - [0, 0]
  - [23.32, 0]
  - [23.32, 68]
```

To read pixel coordinates, open a frame in any image editor or use a quick OpenCV mouse callback. If `pitch_corners_px` is `null`, speed and radar are skipped and the rest of the pipeline still runs.

> Calibration assumes a mostly static camera. Automatic homography is on the roadmap.

## Project structure

```
football-analytics-yolo/
├── main.py                     # CLI entry point
├── config.yaml                 # Model, thresholds, pitch calibration
├── football_analytics/
│   ├── constants.py            # Class IDs
│   ├── detection.py            # YOLO wrapper (COCO / fine-tuned)
│   ├── tracking.py             # ByteTrack player tracking
│   ├── team_classifier.py      # Jersey colour extraction + team clustering
│   ├── ball.py                 # Ball outlier removal + interpolation
│   ├── possession.py           # Ball possession logic
│   ├── view_transformer.py     # Homography pixels → metres
│   ├── speed.py                # Speed & distance estimation
│   ├── radar.py                # 2D pitch minimap
│   ├── annotation.py           # Frame drawing (OpenCV)
│   └── pipeline.py             # Two-pass processing pipeline
├── scripts/
│   └── train.py                # Fine-tune YOLO on Roboflow dataset
├── tests/                      # Unit tests (synthetic data, no weights needed)
├── assets/                     # Demo GIF / screenshots
├── requirements.txt
└── requirements-dev.txt
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use synthetic data only (generated frames, coloured crops, simulated trajectories), so they need no model weights or network access. They run automatically on every push through GitHub Actions.

## Roadmap

- [ ] **Automatic homography**: train a pitch keypoint detection model (YOLO-pose) so calibration no longer needs hand-picked points, and camera movement is handled.
- [ ] **Better team clustering**: use SigLIP embeddings with UMAP and KMeans instead of raw colours, for more robustness to lighting and similar kits.
- [ ] **Event detection**: passes, shots and interceptions from ball and possession dynamics.
- [ ] Heatmaps and per-player statistics export (CSV / JSON).
- [ ] Real-time inference with TensorRT.

## Author

**Amine Oubraim**: engineer (ENSAM) specialising in applied AI, from R&D to real-world use.

- LinkedIn: [linkedin.com/in/your-profile](https://www.linkedin.com/in/your-profile)
- GitHub: [github.com/your-username](https://github.com/your-username)

## License

This project is released under the [MIT License](LICENSE).
