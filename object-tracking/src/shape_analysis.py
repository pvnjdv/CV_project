from math import hypot, log10
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def contour_centroid(contour: np.ndarray) -> Optional[Tuple[int, int]]:
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy)


def compute_hu_moments(contour: np.ndarray) -> List[float]:
    """Return 7 log-scaled Hu moments for shape description (rotation/scale/translation invariant)."""
    moments = cv2.moments(contour)
    hu = cv2.HuMoments(moments).flatten()
    # Log-scale to bring values to comparable magnitudes (standard practice)
    log_hu = []
    for val in hu:
        if val != 0:
            log_hu.append(-1.0 * (1 if val >= 0 else -1) * log10(abs(val)))
        else:
            log_hu.append(0.0)
    return log_hu


def extract_shape_features(contour: np.ndarray) -> Dict[str, float]:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h if h > 0 else 0.0

    # Circularity: 1.0 = perfect circle, <1 = irregular shape
    circularity = 0.0
    if perimeter > 0:
        circularity = (4.0 * np.pi * area) / (perimeter * perimeter)

    # Extent: ratio of contour area to bounding rectangle area
    bbox_area = float(w * h)
    extent = area / bbox_area if bbox_area > 0 else 0.0

    # Convexity ratio: contour area / convex hull area (1.0 = fully convex)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    convexity_ratio = area / hull_area if hull_area > 0 else 1.0

    # Hu moments — 7 rotation/scale/translation-invariant boundary descriptors
    hu_moments = compute_hu_moments(contour)

    features: Dict[str, float] = {
        "area": area,
        "perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "extent": extent,
        "convexity_ratio": convexity_ratio,
        "bbox_x": float(x),
        "bbox_y": float(y),
        "bbox_w": float(w),
        "bbox_h": float(h),
    }

    # Add Hu moments as hu_0 through hu_6
    for i, val in enumerate(hu_moments):
        features[f"hu_{i}"] = val

    return features


def compare_contours(candidate: np.ndarray, reference: np.ndarray) -> float:
    return float(cv2.matchShapes(candidate, reference, cv2.CONTOURS_MATCH_I1, 0.0))


def euclidean_distance(
    p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]
) -> float:
    if p1 is None or p2 is None:
        return float("inf")
    return float(hypot(p1[0] - p2[0], p1[1] - p2[1]))
