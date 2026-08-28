from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _draw_trajectory(frame: np.ndarray, trajectory: List[Tuple[int, int]]) -> None:
    if len(trajectory) < 2:
        return
    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i - 1], trajectory[i], (255, 180, 0), 2)


def draw_tracking_overlay(frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    output = frame.copy()
    status = result.get("status", "unknown")
    object_id = result.get("object_id", 1)
    centroid = result.get("centroid")
    contour = result.get("contour")
    direction = result.get("direction", "stationary")
    shape_score = result.get("shape_score")
    trajectory = result.get("trajectory", [])

    color = (30, 220, 30) if status == "tracked" else (20, 20, 240)

    if contour is not None:
        cv2.drawContours(output, [contour], -1, color, 2)
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

    if centroid is not None:
        cv2.circle(output, centroid, 5, (0, 255, 255), -1)
        cv2.putText(
            output,
            f"C: ({centroid[0]}, {centroid[1]})",
            (centroid[0] + 8, centroid[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    _draw_trajectory(output, trajectory)

    score_text = "n/a" if shape_score is None else f"{shape_score:.4f}"
    lines = [
        f"Object ID: {object_id}",
        f"Status: {status}",
        f"Direction: {direction}",
        f"Shape score: {score_text}",
    ]

    y = 25
    for line in lines:
        cv2.putText(
            output,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        y += 26

    return output
