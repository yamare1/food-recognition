import hashlib
import io

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Analysis, Food
from ..schemas import AnalysisOut, FoodOut, Nutrition, PortionOut, PredictionOut
from ..services.nutrition import scale_nutrition
from ..services.portion import estimate_portion

router = APIRouter(prefix="/api", tags=["analyze"])

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def read_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.verify()  # catches truncated/corrupt files
        image = Image.open(io.BytesIO(data))  # verify() leaves the image unusable; reopen
    except (UnidentifiedImageError, OSError, SyntaxError) as err:
        raise HTTPException(400, "That file isn't a readable image.") from err
    if image.format not in ALLOWED_FORMATS:
        raise HTTPException(415, "Upload a JPEG, PNG or WebP image.")
    # Phone photos are often stored sideways with an EXIF tag saying how to rotate them.
    # Browsers apply it; PIL doesn't, so without this the model sees the photo rotated.
    return ImageOps.exif_transpose(image)


@router.post("/analyze", response_model=AnalysisOut)
# A plain `def`: FastAPI runs it in a worker thread, so model inference and DB calls
# don't block the event loop.
def analyze(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"Image is larger than {get_settings().max_upload_mb} MB.")
    if not data:
        raise HTTPException(400, "The upload was empty.")

    image = read_image(data)
    classifier = request.app.state.classifier
    preds = classifier.predict(image, k=5)

    foods = {f.name: f for f in db.scalars(select(Food).where(Food.name.in_([p.label for p in preds])))}
    preds = [p for p in preds if p.label in foods]
    if not preds:
        raise HTTPException(500, "The classifier returned labels that aren't in the nutrition table.")

    top = foods[preds[0].label]
    portion = estimate_portion(image, top.serving_g)

    analysis = Analysis(
        image_sha256=hashlib.sha256(data).hexdigest(),
        food_id=top.id,
        confidence=preds[0].probability,
        predictions=[{"label": p.label, "probability": round(p.probability, 4)} for p in preds],
        estimated_grams=portion.grams,
        fill_ratio=portion.fill_ratio,
    )
    db.add(analysis)
    db.commit()

    return AnalysisOut(
        analysis_id=analysis.id,
        classifier=classifier.name,
        predictions=[
            PredictionOut(name=p.label, display_name=foods[p.label].display_name, probability=round(p.probability, 4))
            for p in preds
        ],
        food=FoodOut.model_validate(top),
        portion=PortionOut(grams=portion.grams, fill_ratio=portion.fill_ratio, method=portion.method),
        nutrition=Nutrition(grams=portion.grams, **scale_nutrition(top, portion.grams)),
    )
