# Plate: food recognition and nutrition

Upload a photo of a meal. The app identifies the dish (one of the 101 classes in
[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)), estimates the
portion and shows its nutrition. You can then ask questions about it in plain English:
"how much protein in 2 servings?", "is it vegan?", "is this healthier than french fries?"

**Model accuracy (Food-101 test set, 25,250 images):** 87.6% top-1 · 97.7% top-5 ([metrics](ml/metrics.json))

**Stack:** React (Vite) · FastAPI · MySQL (SQLAlchemy) · PyTorch (EfficientNet-B0) · Docker · GitHub Actions

**Live demo:** https://food-recognition-production-e5e0e107.up.railway.app

![screenshot](docs/screenshot.png)

## How it works

```
React (Vite)  ──POST /api/analyze──▶  FastAPI ──▶ EfficientNet-B0 (Food-101, top-5)
     │                                   │──▶ portion heuristic (food share of frame)
     │                                   └──▶ MySQL: nutrition table, analyses, questions
     └────────POST /api/ask─────────▶  FastAPI ──▶ rule-based parser over the nutrition facts
                                                  (optional: LLM answer grounded in the same facts)
```

| Endpoint | What it does |
|---|---|
| `POST /api/analyze` | Image upload (JPEG/PNG/WebP, ≤ 8 MB) → top-5 predictions, portion estimate and nutrition. Saved to `analyses`. |
| `POST /api/ask` | `{question, food, grams, analysis_id?}` → answer, detected intent, and whether it came from the rules or an LLM. Saved to `questions`. |
| `GET /api/foods?q=` | Search the 101 foods. |
| `GET /api/foods/{name}?grams=` | Nutrition for any amount of a food. |
| `GET /api/history` | Recent analyses, with how many questions were asked about each (a `GROUP BY` subquery joined to `analyses`). |
| `GET /api/health` | Status, loaded classifier and row count. |

Interactive API docs are served at `/docs`.

### Design notes

- **Classifier.** EfficientNet-B0 pretrained on ImageNet, fine-tuned on Food-101's official
  75,750-image training split: the head alone for 1 epoch, then the whole network, with a
  one-cycle LR schedule, label smoothing and mixed precision. A 5% validation split is held out
  from the training images to choose the checkpoint, and the 25,250-image test split is scored
  once at the end. See [`ml/train_classifier.py`](ml/train_classifier.py).
- **Portion estimate.** One photo has no scale, so this is a heuristic, not a measurement.
  Pixels that differ from the background colour (taken from the photo's border) and don't look
  like a plate (bright and colourless) count as food. That share of the frame scales a typical
  serving, clamped to 0.5×–1.75×. The UI shows the estimate and lets you correct it.
- **Nutrition data.** `backend/data/food101_nutrition.csv` holds approximate per-100 g values
  for each dish. Recipes vary a lot, and the UI says so. A test checks every row against the
  4/9/4 kcal-per-gram rule.
- **Answers stay grounded.** The rule-based parser answers from the nutrition table. If
  `OPENAI_API_KEY` is set, an LLM rewrites the answer, but it only sees those same facts. If the
  LLM call fails, the app falls back to the rule-based answer.
- **Corrections.** If the top prediction is wrong, you can pick one of the other four, and the
  nutrition updates.

## Run it locally

You need Python 3.11+, Node 20+ and MySQL 8 (or `docker compose`).

```bash
# 1. Database
mysql -u root -p -e "CREATE DATABASE food; CREATE USER 'food'@'localhost' IDENTIFIED BY 'food';
                     GRANT ALL ON food.* TO 'food'@'localhost';"

# 2. API (tables are created and seeded on startup)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-ml.txt
cp .env.example .env            # CLASSIFIER=stub works before you have weights
uvicorn app.main:app --reload   # http://localhost:8000/docs

# 3. Web app (proxies /api to :8000)
cd ../frontend
npm install
npm run dev                     # http://localhost:5173
```

Or run everything in containers with `docker compose up --build`, then open http://localhost:8000.

## Train the classifier

On a GPU (a free Colab T4 is enough):

```bash
pip install -r ml/requirements.txt
python ml/train_classifier.py --data-dir data --epochs 8
cp weights/efficientnet_b0_food101.pth backend/weights/
```

This downloads Food-101 (about 5 GB), trains, and writes the weights and `weights/metrics.json`
(validation history and final test accuracy). The checkpoint is about 17 MB, so it's committed to
the repo for deployment. `--smoke-test` runs the whole pipeline on tiny random data in seconds;
CI runs it on every push.

No GPU? Set `CLASSIFIER=hf` to use a public Food-101 checkpoint from the Hugging Face Hub
(`nateraw/food` by default; also run `pip install transformers`).

## Tests

```bash
cd backend && pytest        # 39 tests: API, Q&A parser, portion heuristic, data checks; runs against MySQL
cd frontend && npm test     # 13 tests: upload flow, corrections, low-confidence warning, slider, Q&A, errors (Vitest + Testing Library)
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the backend tests against a MySQL 8.4
service container, plus lint, the frontend tests and build, and the training smoke test.

## Project layout

```
backend/
  app/
    main.py            FastAPI app; serves the built React app in production
    models.py          SQLAlchemy tables: foods, analyses, questions
    routers/           analyze, ask, foods, history
    services/          classifier, portion, nutrition, qa
  data/food101_nutrition.csv
  tests/
frontend/
  src/App.jsx, components/, api.js, nutrition.js, __tests__/
ml/train_classifier.py
Dockerfile, docker-compose.yml, DEPLOY.md
```

## Limitations

- It only knows the 101 Food-101 dishes and assumes one dish per photo.
- The portion is a rough estimate. It's best used as a starting point that you adjust.
- Nutrition values are typical averages, not lab measurements.

## License

MIT
