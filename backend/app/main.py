import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from .models import Food
from .routers import analyze, ask, foods, history
from .schemas import HealthOut
from .seed import init_db
from .services.classifier import build_classifier

logging.basicConfig(level=logging.INFO)

# In production the React build is copied here (see the Dockerfile) and served by FastAPI.
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db()
    app.state.classifier = build_classifier(settings.classifier, settings.model_path, settings.hf_model_id)
    logging.getLogger(__name__).info("Classifier ready: %s", app.state.classifier.name)
    yield


app = FastAPI(title="Food Recognition API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

for r in (foods.router, analyze.router, ask.router, history.router):
    app.include_router(r)


@app.get("/api/health", response_model=HealthOut, tags=["health"])
def health(db: Session = Depends(get_db)):
    return HealthOut(
        status="ok",
        classifier=app.state.classifier.name,
        foods_loaded=db.scalar(select(func.count(Food.id))),
    )


if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        file = STATIC_DIR / path
        if path and file.is_file() and STATIC_DIR in file.resolve().parents:
            return FileResponse(file)
        return FileResponse(STATIC_DIR / "index.html")
