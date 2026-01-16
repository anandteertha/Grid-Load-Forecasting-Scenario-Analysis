"""Tests for API endpoints."""
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_list_experiments():
    """Test listing experiments."""
    response = client.get("/experiments")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_list_scenarios():
    """Test listing scenarios."""
    response = client.get("/scenarios")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_invalid_endpoint():
    """Test invalid endpoint returns 404."""
    response = client.get("/nonexistent")
    assert response.status_code == 404

