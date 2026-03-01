"""
Integration tests for FastAPI endpoints.
Uses TestClient — no live server required.

Run with: pytest tests/test_api.py -v
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))


# Mock the recommender before importing the app
MOCK_RESULTS = [
    {
        "name": "Python (New)",
        "url": "https://www.shl.com/solutions/products/product-catalog/view/python-new/",
        "description": "Multi-choice test that measures knowledge of Python.",
        "test_type": ["Knowledge & Skills"],
        "duration": 11,
        "adaptive_support": "No",
        "remote_support": "Yes",
    },
    {
        "name": "Technology Professional 8.0",
        "url": "https://www.shl.com/solutions/products/product-catalog/view/technology-professional/",
        "description": "Assesses key behavioral attributes for tech roles.",
        "test_type": ["Competencies", "Personality & Behavior"],
        "duration": 16,
        "adaptive_support": "No",
        "remote_support": "Yes",
    },
]


@pytest.fixture
def client():
    """Create test client with mocked recommender."""
    with patch("pipeline.recommender.get_recommender") as mock_get:
        mock_recommender = MagicMock()
        mock_recommender.recommend.return_value = MOCK_RESULTS
        mock_get.return_value = mock_recommender

        # Also mock the retriever collection count for startup
        with patch("pipeline.embedder.get_embedder") as mock_embedder:
            mock_emb = MagicMock()
            mock_emb.collection.count.return_value = 400
            mock_embedder.return_value = mock_emb

            from api.main import app
            with TestClient(app) as c:
                yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_healthy_status(self, client):
        response = client.get("/health")
        data = response.json()
        assert data == {"status": "healthy"}

    def test_health_content_type(self, client):
        response = client.get("/health")
        assert "application/json" in response.headers["content-type"]


class TestRecommendEndpoint:
    def test_returns_200_on_valid_query(self, client):
        response = client.post(
            "/recommend",
            json={"query": "Java developer who collaborates with teams"},
        )
        assert response.status_code == 200

    def test_response_has_recommended_assessments_key(self, client):
        response = client.post(
            "/recommend",
            json={"query": "Python developer"},
        )
        data = response.json()
        assert "recommended_assessments" in data

    def test_each_result_has_required_fields(self, client):
        response = client.post(
            "/recommend",
            json={"query": "Data analyst with SQL skills"},
        )
        data = response.json()
        assessments = data["recommended_assessments"]
        assert len(assessments) > 0

        required_fields = {"url", "name", "adaptive_support", "description",
                           "duration", "remote_support", "test_type"}
        for assessment in assessments:
            assert required_fields.issubset(assessment.keys()), \
                f"Missing fields: {required_fields - assessment.keys()}"

    def test_adaptive_support_is_yes_or_no(self, client):
        response = client.post("/recommend", json={"query": "Any job"})
        data = response.json()
        for a in data["recommended_assessments"]:
            assert a["adaptive_support"] in ("Yes", "No")
            assert a["remote_support"] in ("Yes", "No")

    def test_test_type_is_list(self, client):
        response = client.post("/recommend", json={"query": "Software engineer"})
        data = response.json()
        for a in data["recommended_assessments"]:
            assert isinstance(a["test_type"], list)

    def test_duration_is_integer(self, client):
        response = client.post("/recommend", json={"query": "Any role"})
        data = response.json()
        for a in data["recommended_assessments"]:
            assert isinstance(a["duration"], int)

    def test_empty_query_returns_422(self, client):
        response = client.post("/recommend", json={"query": ""})
        assert response.status_code == 422

    def test_missing_query_field_returns_422(self, client):
        response = client.post("/recommend", json={})
        assert response.status_code == 422

    def test_whitespace_only_query_returns_422(self, client):
        response = client.post("/recommend", json={"query": "   "})
        assert response.status_code == 422

    def test_url_field_is_valid_string(self, client):
        response = client.post("/recommend", json={"query": "Software tester"})
        data = response.json()
        for a in data["recommended_assessments"]:
            assert isinstance(a["url"], str)
            assert a["url"].startswith("http")
