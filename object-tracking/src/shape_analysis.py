from math import hypot
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def contour_centroid(contour: np.ndarray) -> Optional[Tuple[int, int]]:
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy)


def extract_shape_features(contour: np.ndarray) -> Dict[str, float]:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h if h > 0 else 0.0

    circularity = 0.0
    if perimeter > 0:
        circularity = (4.0 * np.pi * area) / (perimeter * perimeter)

    return {
        "area": area,
        "perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "bbox_x": float(x),
        "bbox_y": float(y),
        "bbox_w": float(w),
        "bbox_h": float(h),
    }


def compare_contours(candidate: np.ndarray, reference: np.ndarray) -> float:
    return float(cv2.matchShapes(candidate, reference, cv2.CONTOURS_MATCH_I1, 0.0))


def euclidean_distance(
    p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]
) -> float:
    if p1 is None or p2 is None:
        return float("inf")
    return float(hypot(p1[0] - p2[0], p1[1] - p2[1]))
