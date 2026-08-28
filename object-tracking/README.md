# Object Tracking Using Boundary Shapes with Reference Models and Centroid Analysis

A simple and reliable classical computer-vision project for tracking one moving object in video using boundary shape features and centroid continuity.

## 1. Objective

Track one moving target object in a video by combining:
- HSV color segmentation
- Contour shape comparison against a reference model
- Centroid distance tracking across frames

No deep learning is used.

## 2. Project Structure

```text
object-tracking/
├── data/
│   ├── input/
│   ├── reference/
│   └── output/
├── src/
│   ├── main.py
│   ├── segmentation.py
│   ├── shape_analysis.py
│   ├── reference_model.py
│   ├── tracker.py
│   └── visualization.py
├── models/
│   └── reference_model.json
├── CODE_EXPLANATION.md
├── requirements.txt
└── README.md
```

## 3. Input

Required input:
- One video file path passed with `--input`

Recommended:
- Simple background
- One object with a distinct color

Example input path:
- `data/input/input.mp4`

## 4. Output

Generated files:
- `data/output/tracked_output.mp4`
- `data/output/tracking_results.csv`

Video overlay includes:
- Target contour
- Bounding box
- Centroid point and coordinates
- Object ID
- Tracking status
- Direction
- Shape similarity score
- Trajectory path

CSV columns:
- frame
- centroid_x
- centroid_y
- area
- perimeter
- aspect_ratio
- circularity
- shape_score
- direction
- status

## 5. Processing Pipeline

```text
Input Video
  -> Read Frames
  -> HSV Color Segmentation
  -> Binary Mask
  -> Morphological Cleanup
  -> Find Contours
  -> Filter Contours by Area
  -> Extract Shape Features
  -> Compare with Reference Model
  -> Calculate Centroid
  -> Track Using Centroid Distance
  -> Draw Result
  -> Output Video + CSV
```

## 6. Module Overview

- `src/segmentation.py`
  - HSV thresholding
  - Morphological cleanup
  - Contour extraction and area filtering

- `src/shape_analysis.py`
  - Feature extraction: area, perimeter, aspect ratio, circularity
  - Centroid computation from moments
  - Shape comparison using `cv2.matchShapes`

- `src/reference_model.py`
  - Build, save, and load reference model JSON
  - Stores contour points and numeric reference features

- `src/tracker.py`
  - Scores candidate contours each frame
  - Chooses best object using shape, feature, and centroid continuity
  - Maintains status, direction, and trajectory

- `src/visualization.py`
  - Draws all tracking overlays on output frames

- `src/main.py`
  - Orchestrates complete pipeline
  - Writes output MP4 and CSV

## 7. Reference Model

Reference model file:
- `models/reference_model.json`

Contains:
- area
- perimeter
- aspect_ratio
- circularity
- contour

If the file is missing or invalid, the project builds a new model from the first valid contour found.

## 8. Configuration Parameters

Common run-time flags:
- `--hsv-lower` and `--hsv-upper` for color range
- `--min-area` and `--max-area` for contour size filtering
- `--max-shape-score` for shape matching strictness
- `--max-centroid-distance` for frame-to-frame continuity

Tune these to tell the tracker which object to follow.

## 9. Setup

From project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 10. How To Run

Basic run:

```bash
python src/main.py \
  --input data/input/input.mp4 \
  --output-video data/output/tracked_output.mp4 \
  --output-csv data/output/tracking_results.csv \
  --reference-model models/reference_model.json
```

Example with custom thresholds:

```bash
python src/main.py \
  --input data/input/input.mp4 \
  --hsv-lower 35,60,60 \
  --hsv-upper 85,255,255 \
  --min-area 500 \
  --max-area 50000 \
  --max-shape-score 0.2 \
  --max-centroid-distance 80
```

## 11. Safety and Edge Cases

Handled in code:
- Missing input video path
- Unopenable video stream
- Zero-area moment contours (skipped safely)
- Lost object frames (`status=lost`)
- Invalid placeholder reference model (auto-rebuild)

## 12. Quick Troubleshooting

- If object is not detected:
  - Expand HSV range
  - Lower `--min-area`
  - Check object color contrast

- If wrong object is tracked:
  - Tighten HSV range
  - Reduce `--max-shape-score`
  - Reduce `--max-centroid-distance`

- If output files are empty:
  - Verify input path and file format
  - Confirm video opens in OpenCV

## 13. Extra Documentation

For easy explanation of each source file, see:
- `CODE_EXPLANATION.md`
