from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Analysis, Question
from ..schemas import AskIn, AskOut
from ..services.qa import answer_question
from .foods import get_food_or_404

router = APIRouter(prefix="/api", tags=["ask"])


@router.post("/ask", response_model=AskOut)
def ask(body: AskIn, db: Session = Depends(get_db)):
    food = get_food_or_404(db, body.food)
    if body.analysis_id is not None and db.get(Analysis, body.analysis_id) is None:
        raise HTTPException(404, f"Unknown analysis {body.analysis_id}")

    settings = get_settings()
    answer = answer_question(
        db, body.question, food, body.grams or food.serving_g, settings.openai_api_key, settings.openai_model
    )

    db.add(
        Question(
            analysis_id=body.analysis_id,
            food_id=food.id,
            grams=answer.grams,
            question=body.question,
            answer=answer.text,
            intent=answer.intent,
            source=answer.source,
        )
    )
    db.commit()
    return AskOut(answer=answer.text, intent=answer.intent, source=answer.source, grams=answer.grams)
