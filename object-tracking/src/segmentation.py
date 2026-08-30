"""
segmentation.py — Multi-modal object segmentation for classical computer vision.
Supports:
  1. Motion-based segmentation (MOG2 Background Subtraction) for arbitrary moving objects.
  2. Color-based segmentation (HSV Thresholding) with auto-calibration and color presets.
  3. Morphological noise filtering and contour extraction.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# Common standard HSV ranges for fast preset selection
COLOR_PRESETS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "Green (e.g. Tennis Ball)": ((35, 60, 60), (85, 255, 255)),
    "Blue (e.g. Sky/Navy Object)": ((95, 80, 50), (135, 255, 255)),
    "Red (Lower & Upper Hue)": ((0, 100, 70), (10, 255, 255)),
    "Yellow (Bright Target)": ((20, 90, 90), (35, 255, 255)),
    "Orange (e.g. Basketball/Cone)": ((10, 100, 100), (25, 255, 255)),
    "Purple / Magenta": ((135, 60, 60), (165, 255, 255)),
    "White / High Brightness": ((0, 0, 180), (180, 50, 255)),
    "Dark / Black": ((0, 0, 0), (180, 255, 50)),
}


@dataclass
class SegmentationConfig:
    mode: str = "motion"  # "motion" (MOG2) or "color" (HSV)
    hsv_lower: Tuple[int, int, int] = (35, 60, 60)
    hsv_upper: Tuple[int, int, int] = (85, 255, 255)
    # Motion background subtractor parameters
    history: int = 500
    var_threshold: float = 16.0
    detect_shadows: bool = False
    learning_rate: float = -1.0  # -1.0 = auto
    # Morphological parameters
    blur_kernel: int = 5
    morph_kernel: int = 5
    open_iterations: int = 1
    close_iterations: int = 2


def create_background_subtractor(config: SegmentationConfig) -> cv2.BackgroundSubtractorMOG2:
    """Instantiate a tuned MOG2 background subtractor for motion segmentation."""
    return cv2.createBackgroundSubtractorMOG2(
        history=config.history,
        varThreshold=config.var_threshold,
        detectShadows=config.detect_shadows,
    )


def auto_calibrate_hsv(
    sample_bgr_roi: np.ndarray,
    h_tol: int = 15,
    s_tol: int = 50,
    v_tol: int = 50,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Automatically calculate optimal lower and upper HSV bounds from an image ROI crop.
    
    Args:
        sample_bgr_roi: Cropped BGR image of the target object.
        h_tol: Hue tolerance window.
        s_tol: Saturation tolerance window.
        v_tol: Value tolerance window.
        
    Returns:
        (hsv_lower, hsv_upper) tuples.
    """
    if sample_bgr_roi is None or sample_bgr_roi.size == 0:
        return ((35, 60, 60), (85, 255, 255))

    hsv_roi = cv2.cvtColor(sample_bgr_roi, cv2.COLOR_BGR2HSV)
    median_h = int(np.median(hsv_roi[:, :, 0]))
    median_s = int(np.median(hsv_roi[:, :, 1]))
    median_v = int(np.median(hsv_roi[:, :, 2]))

    low_h = max(0, median_h - h_tol)
    high_h = min(179, median_h + h_tol)
    low_s = max(20, median_s - s_tol)
    high_s = min(255, median_s + s_tol)
    low_v = max(20, median_v - v_tol)
    high_v = min(255, median_v + v_tol)

    return ((low_h, low_s, low_v), (high_h, high_s, high_v))


def clean_binary_mask(mask: np.ndarray, config: SegmentationConfig) -> np.ndarray:
    """Apply morphological Opening (noise removal) and Closing (hole filling)."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.morph_kernel, config.morph_kernel)
    )
    if config.open_iterations > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config.open_iterations)
    if config.close_iterations > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=config.close_iterations)
    return mask


def segment_by_hsv(frame: np.ndarray, config: SegmentationConfig) -> np.ndarray:
    """Segment frame by target HSV color range."""
    blur_k = max(3, config.blur_kernel | 1)
    blurred = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    lower = np.array(config.hsv_lower, dtype=np.uint8)
    upper = np.array(config.hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    return clean_binary_mask(mask, config)


def segment_by_motion(
    frame: np.ndarray,
    bg_subtractor: cv2.BackgroundSubtractorMOG2,
    config: SegmentationConfig,
) -> np.ndarray:
    """
    Segment moving objects in the frame using Gaussian Mixture Background Modeling (MOG2).
    Works on arbitrary videos with moving objects without requiring specific color tuning.
    """
    blur_k = max(3, config.blur_kernel | 1)
    blurred = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)

    # Apply background subtractor
    fg_mask = bg_subtractor.apply(blurred, learningRate=config.learning_rate)

    # Threshold out shadows if any (shadows are usually marked as gray ~127 by MOG2)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    return clean_binary_mask(fg_mask, config)


def find_candidate_contours(mask: np.ndarray) -> List[np.ndarray]:
    """Find external contours from binary segmentation mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def filter_contours_by_area(
    contours: List[np.ndarray], min_area: float, max_area: float
) -> List[np.ndarray]:
    """Filter contours by minimum and maximum pixel area bounds."""
    filtered: List[np.ndarray] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            filtered.append(contour)
    return filtered
