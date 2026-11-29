from ..models import Food

PER_100G_FIELDS = ["calories", "protein_g", "fat_g", "carbs_g", "fiber_g", "sugar_g", "sodium_mg"]


def scale_nutrition(food: Food, grams: float) -> dict[str, float]:
    """Nutrition for `grams` of a food, from its per-100 g values."""
    factor = grams / 100.0
    return {f: round(getattr(food, f) * factor, 1) for f in PER_100G_FIELDS}
