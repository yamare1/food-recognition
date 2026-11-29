"""Tests run against a real MySQL database (set TEST_DATABASE_URL), the same engine as production."""

import io
import os

os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "mysql+pymysql://food:food@127.0.0.1:3306/food_test")
os.environ["CLASSIFIER"] = "stub"
os.environ.pop("OPENAI_API_KEY", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from app.db import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def fresh_schema():
    Base.metadata.drop_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # runs the lifespan: creates tables, seeds foods, loads classifier
        yield c


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


def make_image(fill: float = 0.45, fmt: str = "JPEG", color=(200, 80, 40)) -> bytes:
    """A plain background with a centred square covering `fill` of the frame."""
    size = 200
    img = Image.new("RGB", (size, size), (245, 245, 245))
    side = int(size * fill**0.5)
    start = (size - side) // 2
    ImageDraw.Draw(img).rectangle([start, start, start + side, start + side], fill=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def image_bytes():
    return make_image()
