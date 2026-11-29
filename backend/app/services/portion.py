"""Rough portion-size estimate from how much of the photo the food fills.

This is a heuristic, not a measurement: a single photo has no scale, so the
estimate starts from a typical serving of the predicted food and scales it by
the share of the frame that looks like food. The UI lets the user correct it.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

# Share of the frame a typical single serving fills in a close-up food photo
# (Food-101 images are mostly close-ups).
TYPICAL_FILL = 0.45
MIN_SCALE, MAX_SCALE = 0.5, 1.75


@dataclass
class PortionEstimate:
    grams: float
    fill_ratio: float
    method: str = "fill-ratio heuristic"


# A pixel counts as food if its colour is far from the table/background colour...
BACKGROUND_DISTANCE = 50.0
# ...and it doesn't look like a plate or bowl (bright and nearly colourless).
PLATE_MAX_SATURATION = 0.18
PLATE_MIN_VALUE = 0.7


def food_fill_ratio(image: Image.Image) -> float:
    """Share of the frame that looks like food rather than background or plate."""
    small = image.convert("RGB").resize((128, 128))
    rgb = np.asarray(small, dtype=np.float32)

    # The photo's outer border is usually table or background, so use its median colour.
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    background = np.median(border, axis=0)
    not_background = np.linalg.norm(rgb - background, axis=2) > BACKGROUND_DISTANCE

    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    plate_like = (hsv[..., 1] < PLATE_MAX_SATURATION) & (hsv[..., 2] > PLATE_MIN_VALUE)

    return float((not_background & ~plate_like).mean())


def estimate_portion(image: Image.Image, serving_g: float) -> PortionEstimate:
    fill = food_fill_ratio(image)
    scale = min(MAX_SCALE, max(MIN_SCALE, fill / TYPICAL_FILL))
    return PortionEstimate(grams=round(serving_g * scale), fill_ratio=round(fill, 3))
