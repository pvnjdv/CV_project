from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from shape_analysis import (
    compare_contours,
    contour_centroid,
    euclidean_distance,
    extract_shape_features,
)


@dataclass
class TrackerConfig:
    max_shape_score: float = 0.2
    max_centroid_distance: float = 80.0
    max_feature_deviation: float = 2.0
    weight_shape: float = 0.6
    weight_distance: float = 0.25
    weight_feature: float = 0.15
    max_trajectory_length: int = 128


@dataclass
class TrackingState:
    object_id: int = 1
    previous_centroid: Optional[Tuple[int, int]] = None
    trajectory: List[Tuple[int, int]] = field(default_factory=list)
    lost_frames: int = 0
    last_direction: str = "stationary"


class CentroidShapeTracker:
    def __init__(self, reference_model: Dict[str, Any], config: TrackerConfig):
        self.reference = reference_model
        self.config = config
        self.state = TrackingState()

    def _feature_distance(self, candidate_features: Dict[str, float]) -> float:
        ref_area = max(float(self.reference["area"]), 1.0)
        ref_perimeter = max(float(self.reference["perimeter"]), 1.0)
        ref_aspect = max(float(self.reference["aspect_ratio"]), 1e-6)
        ref_circularity = max(float(self.reference["circularity"]), 1e-6)

        area_diff = abs(candidate_features["area"] - ref_area) / ref_area
        peri_diff = abs(candidate_features["perimeter"] - ref_perimeter) / ref_perimeter
        aspect_diff = abs(candidate_features["aspect_ratio"] - ref_aspect) / ref_aspect
        circ_diff = abs(candidate_features["circularity"] - ref_circularity) / ref_circularity

        return float(np.mean([area_diff, peri_diff, aspect_diff, circ_diff]))

    def _direction_from_points(
        self, previous: Optional[Tuple[int, int]], current: Optional[Tuple[int, int]]
    ) -> str:
        if previous is None or current is None:
            return self.state.last_direction

        dx = current[0] - previous[0]
        dy = current[1] - previous[1]

        if abs(dx) < 2 and abs(dy) < 2:
            return "stationary"

        horizontal = "right" if dx > 0 else "left"
        vertical = "down" if dy > 0 else "up"

        if abs(dx) > abs(dy) * 1.5:
            return horizontal
        if abs(dy) > abs(dx) * 1.5:
            return vertical
        return f"{vertical}-{horizontal}"

    def update(self, contours: List[np.ndarray], frame_index: int) -> Dict[str, Any]:
        best_candidate: Optional[Dict[str, Any]] = None

        for contour in contours:
            features = extract_shape_features(contour)
            centroid = contour_centroid(contour)
            if centroid is None or features["area"] <= 0:
                continue

            shape_score = compare_contours(contour, self.reference["contour"])
            if shape_score > self.config.max_shape_score:
                continue

            feature_distance = self._feature_distance(features)
            if feature_distance > self.config.max_feature_deviation:
                continue

            centroid_distance = 0.0
            if self.state.previous_centroid is not None:
                centroid_distance = euclidean_distance(
                    centroid, self.state.previous_centroid
                )
                if centroid_distance > self.config.max_centroid_distance:
                    continue

            norm_distance = centroid_distance / max(self.config.max_centroid_distance, 1.0)
            total_score = (
                self.config.weight_shape * shape_score
                + self.config.weight_distance * norm_distance
                + self.config.weight_feature * feature_distance
            )

            candidate = {
                "contour": contour,
                "features": features,
                "centroid": centroid,
                "shape_score": shape_score,
                "feature_distance": feature_distance,
                "centroid_distance": centroid_distance,
                "total_score": total_score,
            }

            if best_candidate is None or candidate["total_score"] < best_candidate["total_score"]:
                best_candidate = candidate

        if best_candidate is None:
            self.state.lost_frames += 1
            return {
                "frame": frame_index,
                "object_id": self.state.object_id,
                "status": "lost",
                "centroid": self.state.previous_centroid,
                "contour": None,
                "features": None,
                "shape_score": None,
                "direction": self.state.last_direction,
                "trajectory": self.state.trajectory.copy(),
            }

        prev = self.state.previous_centroid
        current = best_candidate["centroid"]
        direction = self._direction_from_points(prev, current)

        self.state.previous_centroid = current
        self.state.trajectory.append(current)
        if len(self.state.trajectory) > self.config.max_trajectory_length:
            self.state.trajectory.pop(0)

        self.state.lost_frames = 0
        self.state.last_direction = direction

        return {
            "frame": frame_index,
            "object_id": self.state.object_id,
            "status": "tracked",
            "centroid": current,
            "contour": best_candidate["contour"],
            "features": best_candidate["features"],
            "shape_score": best_candidate["shape_score"],
            "direction": direction,
            "trajectory": self.state.trajectory.copy(),
        }
