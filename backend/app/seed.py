"""Create tables and load the Food-101 nutrition table. Safe to run more than once."""

import csv
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import Base, SessionLocal, engine
from .models import Food

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "food101_nutrition.csv"

NUMERIC = ["calories", "protein_g", "fat_g", "carbs_g", "fiber_g", "sugar_g", "sodium_mg", "serving_g"]


def display_name(name: str) -> str:
    return name.replace("_", " ").capitalize()


def load_rows() -> list[dict]:
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def seed_foods(db: Session) -> int:
    """Insert foods that aren't in the table yet. Returns how many were added."""
    existing = set(db.scalars(select(Food.name)))
    added = 0
    for row in load_rows():
        if row["name"] in existing:
            continue
        db.add(
            Food(
                name=row["name"],
                display_name=display_name(row["name"]),
                vegetarian=row["vegetarian"] == "1",
                allergens=row["allergens"],
                **{k: float(row[k]) for k in NUMERIC},
            )
        )
        added += 1
    db.commit()
    return added


def init_db() -> None:
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed_foods(db)


if __name__ == "__main__":
    init_db()
    print("Database ready.")
