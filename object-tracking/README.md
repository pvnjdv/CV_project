# Object Tracking Using Boundary Shapes with Reference Models and Centroid Analysis

A simple classical computer-vision tracker that follows one moving object in a video using color segmentation, contour shape matching, and centroid continuity.

## Module overview

- `src/segmentation.py`
  - Converts frames to HSV.
  - Creates a binary mask with configurable thresholds.
  - Cleans the mask with morphological operations.
  - Extracts and area-filters candidate contours.

- `src/shape_analysis.py`
  - Computes contour features: area, perimeter, aspect ratio, circularity.
  - Computes centroid using image moments.
  - Compares contour shape against reference with `cv2.matchShapes()`.

- `src/reference_model.py`
  - Builds a reference model from a selected contour.
  - Stores model data to JSON (`models/reference_model.json`).
  - Loads the model back for future runs.

- `src/tracker.py`
  - Selects the best candidate each frame using shape score, feature similarity, and centroid distance.
  - Handles lost-object states safely.
  - Maintains trajectory and direction output.

- `src/visualization.py`
  - Draws contour, bounding box, centroid, object ID, status, direction, shape score, and trajectory.

- `src/main.py`
  - Runs the full pipeline end-to-end.
  - Writes `data/output/tracked_output.mp4` and `data/output/tracking_results.csv`.

## Processing pipeline

Input Video -> Read Frames -> HSV Color Segmentation -> Binary Mask -> Morphological Cleanup -> Find Contours -> Filter Contours by Area -> Extract Shape Features -> Compare with Reference Model -> Calculate Centroid -> Track Using Centroid Distance -> Draw Result -> Output Video

## Setup

From the project root (`object-tracking/`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/main.py \
  --input data/input/input.mp4 \
  --output-video data/output/tracked_output.mp4 \
  --output-csv data/output/tracking_results.csv \
  --reference-model models/reference_model.json
```

## Important notes

- Start with a simple scene and one target object.
- Tune `--hsv-lower`, `--hsv-upper`, `--min-area`, and `--max-area` for your object color and size.
- If `models/reference_model.json` does not exist, the first valid contour is used to build it automatically.
- Lost tracking is reported with `status=lost` in the CSV.

## CSV format

The generated CSV contains:

`frame, centroid_x, centroid_y, area, perimeter, aspect_ratio, circularity, shape_score, direction, status`
