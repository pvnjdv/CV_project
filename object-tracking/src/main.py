import argparse
import csv
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from reference_model import build_reference_model, load_reference_model, save_reference_model
from segmentation import (
    SegmentationConfig,
    filter_contours_by_area,
    find_candidate_contours,
    segment_by_hsv,
)
from shape_analysis import extract_shape_features
from tracker import CentroidShapeTracker, TrackerConfig
from visualization import draw_tracking_overlay


# ──────────────────────────────────────────────
# Argument parsing helpers
# ──────────────────────────────────────────────

def parse_hsv(value: str) -> Tuple[int, int, int]:
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("HSV must be in H,S,V format")
    try:
        hsv = tuple(int(x.strip()) for x in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("HSV values must be integers") from exc

    if any(x < 0 or x > 255 for x in hsv):
        raise argparse.ArgumentTypeError("HSV values must be between 0 and 255")
    return hsv  # type: ignore[return-value]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Object Tracking Using Boundary Shapes with Reference Models and Centroid Analysis"
    )
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument(
        "--output-video",
        default="data/output/tracked_output.mp4",
        help="Output tracked video path",
    )
    parser.add_argument(
        "--output-csv",
        default="data/output/tracking_results.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--reference-model",
        default="models/reference_model.json",
        help="Reference model JSON path",
    )
    parser.add_argument(
        "--hsv-lower",
        type=parse_hsv,
        default=(35, 60, 60),
        help="Lower HSV threshold, e.g. 35,60,60",
    )
    parser.add_argument(
        "--hsv-upper",
        type=parse_hsv,
        default=(85, 255, 255),
        help="Upper HSV threshold, e.g. 85,255,255",
    )
    parser.add_argument("--min-area", type=float, default=500.0)
    parser.add_argument("--max-area", type=float, default=50000.0)
    parser.add_argument("--blur-kernel", type=int, default=5)
    parser.add_argument("--morph-kernel", type=int, default=5)
    parser.add_argument("--open-iterations", type=int, default=1)
    parser.add_argument("--close-iterations", type=int, default=2)
    parser.add_argument("--max-shape-score", type=float, default=0.2)
    parser.add_argument("--max-centroid-distance", type=float, default=80.0)
    return parser.parse_args()


# ──────────────────────────────────────────────
# Reference model helpers
# ──────────────────────────────────────────────

def initialize_reference_if_needed(
    model_path: str, contours: list
) -> Optional[Dict[str, Any]]:
    model_file = Path(model_path)
    if model_file.exists():
        try:
            model = load_reference_model(model_path)
            if "contour" in model:
                return model
        except (KeyError, ValueError, TypeError):
            pass

    if not contours:
        return None

    reference_contour = max(contours, key=cv2.contourArea)
    model = build_reference_model(reference_contour)
    save_reference_model(model, model_path)
    model["contour"] = reference_contour
    return model


# ──────────────────────────────────────────────
# CSV helpers
# ──────────────────────────────────────────────

CSV_HEADER = [
    "frame",
    "centroid_x",
    "centroid_y",
    "area",
    "perimeter",
    "aspect_ratio",
    "circularity",
    "extent",
    "convexity_ratio",
    "shape_score",
    "direction",
    "status",
]


def result_to_csv_row(frame_index: int, result: Dict[str, Any]) -> list:
    features = result.get("features")
    centroid = result.get("centroid")

    if centroid is None or features is None:
        return [
            frame_index, "", "", "", "", "", "", "", "",
            "",
            result.get("direction", "stationary"),
            result.get("status", "lost"),
        ]

    return [
        frame_index,
        centroid[0],
        centroid[1],
        f"{features['area']:.3f}",
        f"{features['perimeter']:.3f}",
        f"{features['aspect_ratio']:.5f}",
        f"{features['circularity']:.5f}",
        f"{features.get('extent', 0.0):.5f}",
        f"{features.get('convexity_ratio', 1.0):.5f}",
        f"{result.get('shape_score', 0.0):.6f}",
        result.get("direction", "stationary"),
        result.get("status", "tracked"),
    ]


# ──────────────────────────────────────────────
# Core processing engine (reusable by CLI + Streamlit)
# ──────────────────────────────────────────────

def process_video(
    input_path: str,
    output_video_path: str,
    output_csv_path: str,
    reference_model_path: str,
    seg_config: SegmentationConfig,
    tracker_config: TrackerConfig,
    min_area: float,
    max_area: float,
    progress_callback: Optional[Callable[[int, int, np.ndarray, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Run the full tracking pipeline.

    Args:
        progress_callback: Optional callable invoked per-frame with
                           (frame_idx, total_frames, overlay_frame, result_dict).
                           Used by the Streamlit app to show a live progress bar.

    Returns:
        A summary dict with keys: frames_processed, frames_tracked, output_video, output_csv.
    """
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input video not found: {in_path}")

    out_vid = Path(output_video_path)
    out_csv = Path(output_csv_path)
    out_vid.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(out_vid),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    tracker: Optional[CentroidShapeTracker] = None
    frames_tracked = 0

    with out_csv.open("w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_HEADER)

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            mask = segment_by_hsv(frame, seg_config)
            contours = find_candidate_contours(mask)
            contours = filter_contours_by_area(contours, min_area, max_area)

            if tracker is None:
                reference = initialize_reference_if_needed(reference_model_path, contours)
                if reference is not None:
                    tracker = CentroidShapeTracker(reference, tracker_config)

            if tracker is None:
                result: Dict[str, Any] = {
                    "frame": frame_idx,
                    "object_id": 1,
                    "status": "initializing",
                    "centroid": None,
                    "contour": None,
                    "features": None,
                    "shape_score": None,
                    "direction": "stationary",
                    "trajectory": [],
                    # Pipeline stages for Streamlit
                    "mask": mask,
                    "raw_frame": frame,
                }
            else:
                result = tracker.update(contours, frame_idx)
                result["mask"] = mask
                result["raw_frame"] = frame

            if result.get("status") == "tracked":
                frames_tracked += 1

            overlay = draw_tracking_overlay(frame, result)
            writer.write(overlay)
            csv_writer.writerow(result_to_csv_row(frame_idx, result))

            if progress_callback is not None:
                progress_callback(frame_idx, total_frames, overlay, result)

            frame_idx += 1

    cap.release()
    writer.release()

    return {
        "frames_processed": frame_idx,
        "frames_tracked": frames_tracked,
        "output_video": str(out_vid),
        "output_csv": str(out_csv),
    }


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    seg_config = SegmentationConfig(
        hsv_lower=args.hsv_lower,
        hsv_upper=args.hsv_upper,
        blur_kernel=max(3, args.blur_kernel | 1),
        morph_kernel=max(1, args.morph_kernel),
        open_iterations=max(0, args.open_iterations),
        close_iterations=max(0, args.close_iterations),
    )

    tracker_config = TrackerConfig(
        max_shape_score=max(0.0, args.max_shape_score),
        max_centroid_distance=max(1.0, args.max_centroid_distance),
    )

    summary = process_video(
        input_path=args.input,
        output_video_path=args.output_video,
        output_csv_path=args.output_csv,
        reference_model_path=args.reference_model,
        seg_config=seg_config,
        tracker_config=tracker_config,
        min_area=args.min_area,
        max_area=args.max_area,
    )

    print(f"Tracked video saved to: {summary['output_video']}")
    print(f"CSV results saved to:   {summary['output_csv']}")
    print(f"Frames processed: {summary['frames_processed']}")
    print(f"Frames tracked:   {summary['frames_tracked']}")
    print(f"Reference model path: {args.reference_model}")


if __name__ == "__main__":
    main()
