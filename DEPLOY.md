# Deploying

The app ships as **one Docker image**: FastAPI serves both the API and the built React app.
All it needs besides that is a MySQL database. [Railway](https://railway.com) provides both, with
the least setup. It charges by usage; a small always-on app like this typically fits within the
Hobby plan's monthly credit.

## Before you deploy

1. Train the model (see the README) and commit the weights:
   ```bash
   cp weights/efficientnet_b0_food101.pth backend/weights/
   git add backend/weights/efficientnet_b0_food101.pth && git commit -m "Add trained weights"
   git push
   ```
   No weights yet? You can deploy first with `CLASSIFIER=hf`, which downloads a public Food-101
   model on startup. Add `transformers` to `backend/requirements-ml.txt` for that.

## Railway

1. **New Project → Deploy from GitHub repo →** pick `food-recognition`. Railway finds the
   `Dockerfile` and builds it.
2. In the same project, choose **Create → Database → MySQL**.
3. Open the app service's **Variables** tab and add:
   ```
   DATABASE_URL=${{MySQL.MYSQL_URL}}
   CLASSIFIER=efficientnet
   ```
   (`mysql://` URLs are converted to the `mysql+pymysql://` driver automatically.)
   Optionally, also add `OPENAI_API_KEY` for LLM-written answers.
4. **Settings → Networking → Generate Domain.** Railway sets `PORT`, and the container listens on it.
5. Open `https://<your-domain>/api/health`. You should see `"foods_loaded": 101` and your classifier.

On the first start, the app creates its tables and loads the nutrition data. Later starts skip
anything already loaded.

## Anywhere else that runs containers

Build the image with `docker build -t plate .` and run it with `DATABASE_URL` pointing at any
MySQL 8 database:

```bash
docker run -p 8000:8000 -e DATABASE_URL='mysql+pymysql://user:pass@host:3306/food' plate
```

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | local MySQL | `mysql+pymysql://…` or `mysql://…` |
| `CLASSIFIER` | `efficientnet` | `efficientnet`, `hf` or `stub` |
| `MODEL_PATH` | `/app/weights/efficientnet_b0_food101.pth` | |
| `HF_MODEL_ID` | `nateraw/food` | used when `CLASSIFIER=hf` |
| `OPENAI_API_KEY` | unset | turns on LLM answers |
| `OPENAI_MODEL` | `gpt-4o-mini` | |
| `MAX_UPLOAD_MB` | `8` | |
| `PORT` | `8000` | |
