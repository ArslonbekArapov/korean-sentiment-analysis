from fastapi.testclient import TestClient

from ksent.api import MAX_BATCH, create_app


def client(model):
    return TestClient(create_app(model))


def test_health(fake_model):
    with client(fake_model) as c:
        assert c.get("/health").json() == {"status": "ok", "model": "fake"}


def test_predict_positive_and_negative(fake_model):
    with client(fake_model) as c:
        assert c.post("/predict", json={"text": "정말 재밌어요"}).json()["label"] == "positive"
        r = c.post("/predict", json={"text": "최악이다"}).json()
        assert r["label"] == "negative" and r["confidence"] == 0.9


def test_batch(fake_model):
    with client(fake_model) as c:
        r = c.post("/predict/batch", json={"texts": ["좋아요", "별로"]})
        assert r.status_code == 200
        assert [p["label"] for p in r.json()["predictions"]] == ["positive", "negative"]


def test_validation_errors(fake_model):
    with client(fake_model) as c:
        assert c.post("/predict", json={"text": "   "}).status_code == 422
        assert c.post("/predict", json={"text": "가" * 1001}).status_code == 422
        assert c.post("/predict", json={}).status_code == 422
        assert c.post("/predict/batch", json={"texts": []}).status_code == 422
        assert c.post("/predict/batch", json={"texts": ["a"] * (MAX_BATCH + 1)}).status_code == 422


def test_model_failure_returns_500():
    class Broken:
        name = "broken"
        def predict_proba(self, texts):
            raise RuntimeError("boom")
    with client(Broken()) as c:
        r = c.post("/predict", json={"text": "hi"})
        assert r.status_code == 500 and r.json() == {"detail": "prediction failed"}
