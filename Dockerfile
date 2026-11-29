# Single image: builds the React app, then serves it and the API from FastAPI.

FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY backend/requirements.txt backend/requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-ml.txt --index-url https://download.pytorch.org/whl/cpu

COPY backend/ ./
COPY --from=web /web/dist ./static

RUN useradd --create-home app && chown -R app /app
USER app

ENV CLASSIFIER=efficientnet MODEL_PATH=/app/weights/efficientnet_b0_food101.pth PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
