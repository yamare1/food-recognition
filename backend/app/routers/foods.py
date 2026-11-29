from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Food
from ..schemas import FoodNutritionOut, FoodOut, Nutrition
from ..services.nutrition import scale_nutrition

router = APIRouter(prefix="/api/foods", tags=["foods"])


def get_food_or_404(db: Session, name: str) -> Food:
    food = db.scalar(select(Food).where(Food.name == name))
    if food is None:
        raise HTTPException(404, f"Unknown food {name!r}")
    return food


@router.get("", response_model=list[FoodOut])
def search_foods(
    q: str = Query("", max_length=64, description="Substring to search for"),
    limit: int = Query(20, ge=1, le=101),
    db: Session = Depends(get_db),
):
    stmt = select(Food).order_by(Food.name).limit(limit)
    if q.strip():
        term = f"%{q.strip().lower().replace(' ', '_')}%"
        stmt = stmt.where(or_(Food.name.like(term), Food.display_name.like(f"%{q.strip()}%")))
    return db.scalars(stmt).all()


@router.get("/{name}", response_model=FoodNutritionOut)
def food_nutrition(
    name: str,
    grams: float | None = Query(None, gt=0, le=5000, description="Defaults to one typical serving"),
    db: Session = Depends(get_db),
):
    food = get_food_or_404(db, name)
    grams = grams or food.serving_g
    return FoodNutritionOut(
        food=FoodOut.model_validate(food), nutrition=Nutrition(grams=grams, **scale_nutrition(food, grams))
    )
