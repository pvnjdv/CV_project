import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from shape_analysis import extract_shape_features


def _serialize_contour(contour: np.ndarray) -> list:
    contour = contour.reshape(-1, 2)
    return contour.astype(int).tolist()


def _deserialize_contour(points: list) -> np.ndarray:
    contour = np.array(points, dtype=np.int32)
    return contour.reshape(-1, 1, 2)


def build_reference_model(contour: np.ndarray) -> Dict[str, Any]:
    features = extract_shape_features(contour)
    model: Dict[str, Any] = {
        "area": features["area"],
        "perimeter": features["perimeter"],
        "aspect_ratio": features["aspect_ratio"],
        "circularity": features["circularity"],
        "contour": _serialize_contour(contour),
    }
    return model


def save_reference_model(model: Dict[str, Any], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(model, handle, indent=2)


def load_reference_model(path: str) -> Dict[str, Any]:
    model_path = Path(path)
    with model_path.open("r", encoding="utf-8") as handle:
        model = json.load(handle)

    model["contour"] = _deserialize_contour(model["contour"])
    return model
