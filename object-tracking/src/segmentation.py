from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SegmentationConfig:
    hsv_lower: Tuple[int, int, int] = (35, 60, 60)
    hsv_upper: Tuple[int, int, int] = (85, 255, 255)
    blur_kernel: int = 5
    morph_kernel: int = 5
    open_iterations: int = 1
    close_iterations: int = 2


def segment_by_hsv(frame: np.ndarray, config: SegmentationConfig) -> np.ndarray:
    """Return a cleaned binary mask for the target color range."""
    blurred = cv2.GaussianBlur(frame, (config.blur_kernel, config.blur_kernel), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    lower = np.array(config.hsv_lower, dtype=np.uint8)
    upper = np.array(config.hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.morph_kernel, config.morph_kernel)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=config.open_iterations)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=config.close_iterations)
    return mask


def find_candidate_contours(mask: np.ndarray) -> List[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def filter_contours_by_area(
    contours: List[np.ndarray], min_area: float, max_area: float
) -> List[np.ndarray]:
    filtered: List[np.ndarray] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            filtered.append(contour)
    return filtered
