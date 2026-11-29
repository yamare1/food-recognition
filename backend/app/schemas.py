from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class FoodOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    display_name: str
    calories: float
    protein_g: float
    fat_g: float
    carbs_g: float
    fiber_g: float
    sugar_g: float
    sodium_mg: float
    serving_g: float
    vegetarian: bool
    allergens: list[str] = Field(validation_alias="allergen_list")


class Nutrition(BaseModel):
    grams: float
    calories: float
    protein_g: float
    fat_g: float
    carbs_g: float
    fiber_g: float
    sugar_g: float
    sodium_mg: float


class FoodNutritionOut(BaseModel):
    food: FoodOut
    nutrition: Nutrition


class PredictionOut(BaseModel):
    name: str
    display_name: str
    probability: float


class PortionOut(BaseModel):
    grams: float
    fill_ratio: float
    method: str


class AnalysisOut(BaseModel):
    analysis_id: int
    classifier: str
    predictions: list[PredictionOut]
    food: FoodOut
    portion: PortionOut
    nutrition: Nutrition


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    food: str = Field(description="Food-101 class name, e.g. 'pad_thai'")
    grams: float | None = Field(default=None, gt=0, le=5000)
    analysis_id: int | None = None


class AskOut(BaseModel):
    answer: str
    intent: str
    source: str
    grams: float


class HistoryItem(BaseModel):
    analysis_id: int
    created_at: datetime
    food: str
    display_name: str
    confidence: float
    estimated_grams: float
    calories: float
    questions_asked: int


class HealthOut(BaseModel):
    status: str
    classifier: str
    foods_loaded: int
