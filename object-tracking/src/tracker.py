"""
tracker.py — Boundary shape and centroid continuity tracker with kinematic state estimation.
"""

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
    max_shape_score: float = 0.80          # Tolerant to natural non-rigid object deformations & motion blur
    max_centroid_distance: float = 150.0   # Maximum frame displacement in pixels (at 30fps)
    max_feature_deviation: float = 5.0     # Relative feature divergence tolerance
    weight_shape: float = 0.30             # Shape similarity weight
    weight_distance: float = 0.55          # Spatial proximity weight (dominant for continuity)
    weight_feature: float = 0.15           # Geometry feature deviation weight
    max_trajectory_length: int = 256       # Max points in trajectory history
    max_lost_frames: int = 15              # Max consecutive frames before declaring permanently lost


@dataclass
class TrackingState:
    object_id: int = 1
    previous_centroid: Optional[Tuple[int, int]] = None
    velocity: Tuple[float, float] = (0.0, 0.0)  # (dx, dy) per frame
    trajectory: List[Tuple[int, int]] = field(default_factory=list)
    lost_frames: int = 0
    last_direction: str = "stationary"


class CentroidShapeTracker:
    """
    Multi-objective tracker combining boundary shape comparison (Hu moments),
    centroid distance continuity, and kinematic velocity estimation.
    """

    def __init__(self, reference_model: Dict[str, Any], config: TrackerConfig):
        self.reference = reference_model
        self.config = config
        self.state = TrackingState()

    def _feature_distance(self, candidate_features: Dict[str, float]) -> float:
        """Compute normalized relative divergence between candidate and reference shape features."""
        ref_area = max(float(self.reference.get("area", 1.0)), 1.0)
        ref_peri = max(float(self.reference.get("perimeter", 1.0)), 1.0)
        ref_aspect = max(float(self.reference.get("aspect_ratio", 1.0)), 1e-6)
        ref_circ = max(float(self.reference.get("circularity", 0.5)), 1e-6)

        # Log ratio for area to handle scale changes smoothly
        area_diff = abs(np.log(candidate_features["area"] / ref_area)) if candidate_features["area"] > 0 else 2.0
        peri_diff = abs(candidate_features["perimeter"] - ref_peri) / ref_peri
        aspect_diff = abs(candidate_features["aspect_ratio"] - ref_aspect) / ref_aspect
        circ_diff = abs(candidate_features["circularity"] - ref_circ) / ref_circ

        return float(np.mean([min(area_diff, 2.0), min(peri_diff, 2.0), min(aspect_diff, 2.0), min(circ_diff, 2.0)]))

    def _direction_from_displacement(self, dx: float, dy: float) -> str:
        """Derive 8-directional movement vector description from displacement."""
        if abs(dx) < 1.5 and abs(dy) < 1.5:
            return "stationary"

        h_dir = "right" if dx > 0 else "left"
        v_dir = "down" if dy > 0 else "up"

        if abs(dx) > abs(dy) * 2.0:
            return h_dir
        if abs(dy) > abs(dx) * 2.0:
            return v_dir
        return f"{v_dir}-{h_dir}"

    def update(self, contours: List[np.ndarray], frame_index: int) -> Dict[str, Any]:
        """
        Evaluate candidate contours for the current frame and update tracking state.
        """
        best_candidate: Optional[Dict[str, Any]] = None

        # Predicted centroid position using kinematic velocity extrapolation
        predicted_pos = None
        if self.state.previous_centroid is not None:
            predicted_pos = (
                int(self.state.previous_centroid[0] + self.state.velocity[0]),
                int(self.state.previous_centroid[1] + self.state.velocity[1]),
            )

        for contour in contours:
            features = extract_shape_features(contour)
            centroid = contour_centroid(contour)
            if centroid is None or features["area"] <= 0:
                continue

            # Spatial distance from previous/predicted location
            search_target = predicted_pos if predicted_pos is not None else self.state.previous_centroid
            centroid_distance = 0.0
            if search_target is not None:
                centroid_distance = euclidean_distance(centroid, search_target)
                if centroid_distance > self.config.max_centroid_distance:
                    continue

            # Boundary shape comparison (Hu Moment disparity)
            shape_score = 0.0
            if "contour" in self.reference and self.reference["contour"] is not None:
                shape_score = compare_contours(contour, self.reference["contour"])

            feat_dist = self._feature_distance(features)

            norm_dist = centroid_distance / max(self.config.max_centroid_distance, 1.0)
            total_cost = (
                self.config.weight_distance * norm_dist
                + self.config.weight_shape * min(shape_score, 2.0)
                + self.config.weight_feature * min(feat_dist, 2.0)
            )

            candidate = {
                "contour": contour,
                "features": features,
                "centroid": centroid,
                "shape_score": shape_score,
                "feature_distance": feat_dist,
                "centroid_distance": centroid_distance,
                "total_score": total_cost,
            }

            if best_candidate is None or candidate["total_score"] < best_candidate["total_score"]:
                best_candidate = candidate

        # Lost frame handling
        if best_candidate is None:
            self.state.lost_frames += 1
            self.state.velocity = (self.state.velocity[0] * 0.5, self.state.velocity[1] * 0.5)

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

        # Tracked candidate update
        curr_centroid = best_candidate["centroid"]
        prev_centroid = self.state.previous_centroid

        if prev_centroid is not None:
            dx = float(curr_centroid[0] - prev_centroid[0])
            dy = float(curr_centroid[1] - prev_centroid[1])
            self.state.velocity = (
                0.6 * dx + 0.4 * self.state.velocity[0],
                0.6 * dy + 0.4 * self.state.velocity[1],
            )
            direction = self._direction_from_displacement(dx, dy)
        else:
            self.state.velocity = (0.0, 0.0)
            direction = "stationary"

        self.state.previous_centroid = curr_centroid
        self.state.trajectory.append(curr_centroid)
        if len(self.state.trajectory) > self.config.max_trajectory_length:
            self.state.trajectory.pop(0)

        self.state.lost_frames = 0
        self.state.last_direction = direction

        return {
            "frame": frame_index,
            "object_id": self.state.object_id,
            "status": "tracked",
            "centroid": curr_centroid,
            "contour": best_candidate["contour"],
            "features": best_candidate["features"],
            "shape_score": best_candidate["shape_score"],
            "direction": direction,
            "trajectory": self.state.trajectory.copy(),
        }
