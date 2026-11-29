from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Food(Base):
    """Nutrition facts per 100 g for one Food-101 class."""

    __tablename__ = "foods"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(80))
    calories: Mapped[float] = mapped_column(Float)
    protein_g: Mapped[float] = mapped_column(Float)
    fat_g: Mapped[float] = mapped_column(Float)
    carbs_g: Mapped[float] = mapped_column(Float)
    fiber_g: Mapped[float] = mapped_column(Float)
    sugar_g: Mapped[float] = mapped_column(Float)
    sodium_mg: Mapped[float] = mapped_column(Float)
    serving_g: Mapped[float] = mapped_column(Float)
    vegetarian: Mapped[bool] = mapped_column(Boolean)
    allergens: Mapped[str] = mapped_column(String(120), default="")

    @property
    def allergen_list(self) -> list[str]:
        return [a for a in self.allergens.split(";") if a]


class Analysis(Base):
    """One uploaded image and what the system predicted for it."""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now, index=True)
    image_sha256: Mapped[str] = mapped_column(String(64), index=True)
    food_id: Mapped[int] = mapped_column(ForeignKey("foods.id"))
    confidence: Mapped[float] = mapped_column(Float)
    predictions: Mapped[list] = mapped_column(JSON)
    estimated_grams: Mapped[float] = mapped_column(Float)
    fill_ratio: Mapped[float] = mapped_column(Float)

    food: Mapped[Food] = relationship(lazy="joined")
    questions: Mapped[list["Question"]] = relationship(back_populates="analysis")


class Question(Base):
    """A natural-language question asked about a food, and the answer given."""

    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    analysis_id: Mapped[int | None] = mapped_column(ForeignKey("analyses.id"), nullable=True)
    food_id: Mapped[int] = mapped_column(ForeignKey("foods.id"))
    grams: Mapped[float] = mapped_column(Float)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    intent: Mapped[str] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(16))

    analysis: Mapped[Analysis | None] = relationship(back_populates="questions")
