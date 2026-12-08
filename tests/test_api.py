"""API smoke tests (no GPU or checkpoint required)."""


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "OptiGuard AI"
    assert "health" in body["links"]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "0.3.0"
    assert "model_loaded" in data
    assert "gpu_available" in data


def test_predict_rejects_non_image(client):
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400
