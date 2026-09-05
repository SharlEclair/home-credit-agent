"""Unit and integration tests for Phase 4: Ease of Use & Ergonomics.

Covers:
1. /health endpoint diagnostics (DuckDB, ChromaDB, Gemini API, SQLite checkpointer)
2. get_system_health client with graceful network error handling
3. render_system_health_drawer UI component states (operational, degraded, unreachable)
4. Dockerfile and docker-compose.yml configuration specifications
"""

import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest
from fastapi.testclient import TestClient
import yaml

from api.main import app
from ui.api_client import get_system_health
from ui.health_drawer import render_system_health_drawer

client = TestClient(app)


# --- 1. FastAPI /health Endpoint Diagnostics ---

def test_health_endpoint_healthy():
    """Verify /health returns 200 and healthy status when all systems are operational."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "duckdb" in data["components"]
    assert "chromadb" in data["components"]
    assert "gemini_api" in data["components"]
    assert "checkpointer" in data["components"]
    assert data["components"]["duckdb"]["status"] == "connected"
    assert len(data["components"]["duckdb"]["tables"]) >= 3


def test_health_endpoint_degraded_when_duckdb_missing():
    """Verify /health reports degraded mode if DuckDB file is missing."""
    with patch("pathlib.Path.exists", return_value=False):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["components"]["duckdb"]["status"] == "error"


def test_health_endpoint_degraded_when_gemini_key_missing():
    """Verify /health reports degraded mode if GEMINI_API_KEY is not configured."""
    with patch("api.main._get_api_key", return_value=""):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["components"]["gemini_api"]["status"] == "missing"


# --- 2. ui.api_client get_system_health Diagnostics Client ---

def test_get_system_health_success():
    """Verify get_system_health parses backend response accurately."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "status": "healthy",
        "version": "0.1.0",
        "components": {"duckdb": {"status": "connected"}}
    }
    mock_resp.raise_for_status.return_value = None

    with patch("requests.get", return_value=mock_resp):
        health = get_system_health()
        assert health["status"] == "healthy"
        assert "duckdb" in health["components"]


def test_get_system_health_unreachable_network():
    """Verify get_system_health returns safe unreachable dict on connection failure."""
    import requests
    with patch("requests.get", side_effect=requests.exceptions.ConnectionError("Connection refused")):
        health = get_system_health()
        assert health["status"] == "unreachable"
        assert "error" in health
        assert "fastapi" in health["components"]


# --- 3. ui.health_drawer Component Rendering ---

def test_render_system_health_drawer_operational():
    """Verify render_system_health_drawer runs cleanly with operational session state."""
    with patch("streamlit.session_state", {
        "system_health": {
            "status": "healthy",
            "timestamp": "2026-09-05T12:00:00Z",
            "components": {
                "duckdb": {"status": "connected", "tables": ["application_train", "bureau", "previous_application"]},
                "chromadb": {"status": "connected", "collections": ["home_credit_golden_queries", "home_credit_columns"]},
                "gemini_api": {"status": "configured", "active_key_prefix": "AIzaSy..."},
                "checkpointer": {"status": "ready"}
            }
        }
    }):
        # Smoke test to ensure no rendering exceptions
        render_system_health_drawer()


def test_render_system_health_drawer_offline():
    """Verify render_system_health_drawer runs cleanly when backend is offline."""
    with patch("streamlit.session_state", {
        "system_health": {
            "status": "unreachable",
            "error": "Connection refused",
            "components": {}
        }
    }):
        render_system_health_drawer()


# --- 4. Docker & Compose Packaging Validation ---

def test_dockerfile_spec():
    """Verify Dockerfile exists and configures Astral UV, multi-stage caching, and ports."""
    dockerfile_path = Path("Dockerfile")
    assert dockerfile_path.exists(), "Dockerfile must be present in root"
    content = dockerfile_path.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in content
    assert "ghcr.io/astral-sh/uv" in content
    assert "EXPOSE 8000 8501" in content


def test_docker_compose_spec():
    """Verify docker-compose.yml defines backend and frontend services with healthchecks."""
    compose_path = Path("docker-compose.yml")
    assert compose_path.exists(), "docker-compose.yml must be present in root"
    with open(compose_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert "services" in config
    assert "backend" in config["services"]
    assert "frontend" in config["services"]

    # Backend specs
    backend = config["services"]["backend"]
    assert "8000:8000" in backend["ports"]
    assert "healthcheck" in backend
    assert "./data:/app/data" in backend["volumes"]

    # Frontend specs
    frontend = config["services"]["frontend"]
    assert "8501:8501" in frontend["ports"]
    assert "backend" in frontend["depends_on"]
    assert "BACKEND_URL=http://backend:8000" in frontend["environment"]
