import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_detect_endpoint():
    with open('test_image.jpg', 'rb') as f:
        response = client.post("/detect/", files={"file": ("test_image.jpg", f, "image/jpeg")})
    assert response.status_code == 200
    assert "detections" in response.json()
