import io

from PIL import Image, ImageDraw

from app.services.portion import MAX_SCALE, MIN_SCALE, estimate_portion, food_fill_ratio
from tests.conftest import make_image


def load(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_white_plate_is_not_counted_as_food():
    img = Image.new("RGB", (200, 200), (120, 84, 60))  # wooden table
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, 180, 180], fill=(245, 243, 238))  # plate: ~50% of frame
    draw.ellipse([60, 60, 140, 140], fill=(214, 150, 60))  # food: ~12.6% of frame
    assert abs(food_fill_ratio(img) - 0.126) < 0.03


def test_fill_ratio_tracks_object_size():
    for fill in (0.2, 0.45, 0.7):
        assert abs(food_fill_ratio(load(make_image(fill=fill, fmt="PNG"))) - fill) < 0.06


def test_blank_image_has_zero_fill():
    assert food_fill_ratio(Image.new("RGB", (64, 64), "white")) == 0.0


def test_portion_is_clamped():
    tiny = estimate_portion(load(make_image(fill=0.01, fmt="PNG")), serving_g=200)
    huge = estimate_portion(load(make_image(fill=0.99, fmt="PNG")), serving_g=200)
    assert tiny.grams == 200 * MIN_SCALE
    assert huge.grams <= 200 * MAX_SCALE
