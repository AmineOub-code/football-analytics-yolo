# ⚽ Football Analytics with YOLO

[![CI](https://github.com/AmineOub-code/football-analytics-yolo/actions/workflows/ci.yml/badge.svg)](https://github.com/AmineOub-code/football-analytics-yolo/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

**From one broadcast video: track the players, tell the teams apart, estimate ball possession and speed, and draw a 2D radar of the pitch.**

![Demo](assets/demo.gif)

<sub>Real output on a DFL Bundesliga broadcast clip (Gladbach vs Wolfsburg): tracked IDs, automatic team colours, ball carrier, live possession, speeds and a camera-compensated radar.</sub>

**What to know first.** Tested on one 10 s clip: 26 track IDs for about 24 people, with no ground truth to compute a tracking score. It is not real time without a GPU (about 4.4 s per frame on 2 CPU cores), and the pitch calibration is manual (4 points on the first frame). [Results and limits](#results-on-real-footage).

---

## Features

- **Object detection**: players, goalkeepers, referees and the ball, using [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Works out of the box with COCO weights and gets better with a fine-tuned football model.
- **Multi-object tracking**: [ByteTrack](https://arxiv.org/abs/2110.06864) (Roboflow `trackers`) gives every player a persistent ID across frames.
- **Unsupervised team assignment**: jersey colours are extracted with per-crop KMeans (background removal), then clustered into 2 teams. Labels are no longer needed, and a per-ID majority vote keeps team assignment stable.
- **Goalkeeper resolution**: each goalkeeper goes to the team whose players' centroid is nearest.
- **Ball interpolation**: outlier rejection plus linear interpolation fill missed detections (motion blur, occlusions).
- **Ball possession**: the nearest player within a distance threshold holds the ball, and possession % is tracked live for each team.
- **Camera motion compensation**: broadcast cameras pan and zoom; frame-to-frame homographies estimated with optical flow on the pitch (players masked out) keep the pixel → metre mapping valid for the whole clip.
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
    A --> M[Camera motion<br/>optical flow]
    M --> G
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
git clone https://github.com/AmineOub-code/football-analytics-yolo.git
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
| `--cache` | Save detections + tracks to a `.pkl` and reuse them on the next run (skips YOLO) | off |

> 💡 A GPU is strongly recommended. On CPU, use `--max-frames` and a lighter model (`yolov8n.pt`) for quick tests.

## Using a fine-tuned model

**Fastest option:** use the YOLOv8x weights already trained on ball / goalkeeper / player / referee by Roboflow (`football-player-detection-v9.pt`, ~130 MB), linked from the [roboflow/sports](https://github.com/roboflow/sports) repository. Put them in `models/` (git-ignored) and pass `--model models/football-player-detection-v9.pt`.

**Train your own:**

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

## Results on real footage

Tested on the first 10 s (250 frames, 1920×1080 @ 25 fps) of the DFL clip `08fd33_0.mp4` with `football-player-detection-v9.pt`:

| Metric | Result |
|---|---|
| People on screen per frame | ~24 (22 players + referees) |
| Distinct track IDs over 10 s | 26 for ~24 people (a plain count: no ground truth, so no MOTA / IDF1) |
| Team colours found (no labels) | white (Gladbach) vs lime (Wolfsburg) ✅ |
| Ball detected | 156 / 250 frames → **214 / 250** after interpolation |
| Speeds | 5–20 km/h for jogging players, consistent through camera pans |
| CPU time (2 cores, no GPU) | ~4.4 s/frame for YOLOv8x @1280; re-render from `--cache`: 15 s |

Reproduce:

```bash
python main.py --source 08fd33_0.mp4 --target output.mp4 \
  --config configs/dfl_08fd33_0.yaml --max-frames 250 --cache tracks.pkl
```

**Known limitations**
- With plain COCO weights there is no referee/goalkeeper class: referees get a team colour. Use the fine-tuned weights.
- The initial calibration is manual (4 points on the first frame). Accuracy drops far from those points and during hard cuts/replays.
- Possession uses a pixel distance threshold, so it is less reliable when the camera zooms in a lot.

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

The points do not have to be a rectangle: any 4 known pitch points work (see `configs/dfl_08fd33_0.yaml`, which uses the centre circle and the halfway line). Calibrate on the **first frame**; camera pan/zoom afterwards is compensated automatically (`camera_motion: true`).

## Project structure

```
football-analytics-yolo/
├── main.py                     # CLI entry point
├── config.yaml                 # Model, thresholds, pitch calibration
├── configs/                    # Example calibrations for real clips
├── football_analytics/
│   ├── constants.py            # Class IDs
│   ├── detection.py            # YOLO wrapper (COCO / fine-tuned)
│   ├── tracking.py             # ByteTrack player tracking
│   ├── team_classifier.py      # Jersey colour extraction + team clustering
│   ├── ball.py                 # Ball outlier removal + interpolation
│   ├── possession.py           # Ball possession logic
│   ├── view_transformer.py     # Homography pixels → metres
│   ├── camera_motion.py        # Pan/zoom compensation (optical flow)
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

- [ ] **Automatic homography**: train a pitch keypoint detection model (YOLO-pose) so the initial calibration no longer needs hand-picked points.
- [ ] **Better team clustering**: use SigLIP embeddings with UMAP and KMeans instead of raw colours, for more robustness to lighting and similar kits.
- [ ] **Event detection**: passes, shots and interceptions from ball and possession dynamics.
- [ ] Heatmaps and per-player statistics export (CSV / JSON).
- [ ] Real-time inference with TensorRT.

## Author

**Amine Oubraim**: engineer (ENSAM) specialising in applied AI, from R&D to real-world use.

- LinkedIn: [linkedin.com/in/amine-o-11769a202](https://www.linkedin.com/in/amine-o-11769a202/)
- GitHub: [github.com/AmineOub-code](https://github.com/AmineOub-code)

## License

The code of this repository is released under the [MIT License](LICENSE).

It depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is not included here and is licensed under **AGPL-3.0**. If you distribute this project together with Ultralytics, or offer it as a network service, the AGPL-3.0 terms (or an Ultralytics commercial licence) apply to the whole. The model weights have their own terms.
