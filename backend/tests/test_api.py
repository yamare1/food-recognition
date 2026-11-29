from tests.conftest import make_image


def upload(client, data: bytes, name="food.jpg", ctype="image/jpeg"):
    return client.post("/api/analyze", files={"file": (name, data, ctype)})


def test_health_reports_seeded_foods(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "classifier": "stub", "foods_loaded": 101}


def test_search_foods(client):
    r = client.get("/api/foods", params={"q": "pad thai"})
    assert r.status_code == 200
    assert [f["name"] for f in r.json()] == ["pad_thai"]
    assert "nuts" in r.json()[0]["allergens"]


def test_food_nutrition_scales_with_grams(client):
    per_100 = client.get("/api/foods/pizza", params={"grams": 100}).json()["nutrition"]
    per_250 = client.get("/api/foods/pizza", params={"grams": 250}).json()["nutrition"]
    assert per_250["calories"] == round(per_100["calories"] * 2.5, 1)


def test_food_defaults_to_serving_size(client):
    body = client.get("/api/foods/pizza").json()
    assert body["nutrition"]["grams"] == body["food"]["serving_g"]


def test_unknown_food_is_404(client):
    assert client.get("/api/foods/not_a_food").status_code == 404


def test_analyze_returns_predictions_portion_and_nutrition(client, image_bytes):
    r = upload(client, image_bytes)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["classifier"] == "stub"
    assert len(body["predictions"]) == 5
    probs = [p["probability"] for p in body["predictions"]]
    assert probs == sorted(probs, reverse=True)
    assert body["food"]["name"] == body["predictions"][0]["name"]
    assert body["portion"]["grams"] > 0
    assert body["nutrition"]["grams"] == body["portion"]["grams"]


def test_analyze_is_deterministic_for_same_image(client, image_bytes):
    a = upload(client, image_bytes).json()
    b = upload(client, image_bytes).json()
    assert a["food"]["name"] == b["food"]["name"]
    assert a["analysis_id"] != b["analysis_id"]


def test_analyze_accepts_png(client):
    assert upload(client, make_image(fmt="PNG"), "food.png", "image/png").status_code == 200


def test_analyze_rejects_non_image(client):
    r = upload(client, b"definitely not an image", "notes.txt", "text/plain")
    assert r.status_code == 400


def test_analyze_rejects_empty_upload(client):
    assert upload(client, b"").status_code == 400


def test_analyze_rejects_oversized_upload(client, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert upload(client, make_image()).status_code == 413


def test_bigger_food_in_frame_means_bigger_portion(client):
    small = upload(client, make_image(fill=0.15, color=(10, 200, 10))).json()
    big = upload(client, make_image(fill=0.75, color=(10, 200, 10))).json()
    # Different images may get different stub labels, so compare against each food's serving size.
    assert small["portion"]["grams"] / small["food"]["serving_g"] < big["portion"]["grams"] / big["food"]["serving_g"]


def test_ask_is_saved_and_counted_in_history(client, image_bytes):
    analysis = upload(client, image_bytes).json()
    r = client.post(
        "/api/ask",
        json={
            "question": "How many calories?",
            "food": analysis["food"]["name"],
            "grams": analysis["portion"]["grams"],
            "analysis_id": analysis["analysis_id"],
        },
    )
    assert r.status_code == 200
    assert r.json()["source"] == "rules"
    assert r.json()["intent"] == "nutrient"

    hist = client.get("/api/history", params={"limit": 50}).json()
    item = next(h for h in hist if h["analysis_id"] == analysis["analysis_id"])
    assert item["questions_asked"] == 1
    assert hist[0]["analysis_id"] >= item["analysis_id"]  # newest first


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": "", "food": "pizza"}).status_code == 422
    assert client.post("/api/ask", json={"question": "hi", "food": "nope"}).status_code == 404
    assert client.post("/api/ask", json={"question": "hi", "food": "pizza", "analysis_id": 10**9}).status_code == 404


def test_unknown_api_route_is_404(client):
    assert client.get("/api/does-not-exist").status_code == 404


def test_exif_rotation_is_applied():
    import io

    from PIL import Image

    from app.routers.analyze import read_image

    # A wide image stored with EXIF orientation 6 ("rotate 90° clockwise to display").
    img = Image.new("RGB", (300, 100), (200, 80, 40))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert read_image(buf.getvalue()).size == (100, 300)
