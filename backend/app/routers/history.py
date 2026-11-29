from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Analysis, Question
from ..schemas import HistoryItem

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history", response_model=list[HistoryItem])
def history(limit: int = Query(10, ge=1, le=100), db: Session = Depends(get_db)):
    """Most recent analyses, with how many questions were asked about each."""
    question_count = (
        select(Question.analysis_id, func.count(Question.id).label("n")).group_by(Question.analysis_id).subquery()
    )
    rows = db.execute(
        select(Analysis, func.coalesce(question_count.c.n, 0))
        .outerjoin(question_count, question_count.c.analysis_id == Analysis.id)
        .order_by(Analysis.created_at.desc(), Analysis.id.desc())
        .limit(limit)
    ).all()
    return [
        HistoryItem(
            analysis_id=a.id,
            created_at=a.created_at,
            food=a.food.name,
            display_name=a.food.display_name,
            confidence=a.confidence,
            estimated_grams=a.estimated_grams,
            calories=round(a.food.calories * a.estimated_grams / 100, 1),
            questions_asked=n,
        )
        for a, n in rows
    ]
