import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

# Load frontend/.env explicitly so it works regardless of working directory
load_dotenv(Path(__file__).resolve().parent / ".env")


class APIError(Exception):
    """User-friendly error raised when the backend API cannot fulfill a request."""


class StudyAssistantClient:
    """HTTP wrapper for the Study Assistant FastAPI backend."""

    def __init__(self) -> None:
        base_url = os.getenv("API_BASE_URL", "").strip()
        if not base_url:
            raise APIError(
                "API_BASE_URL is not configured. Copy frontend/.env.example to "
                "frontend/.env and set API_BASE_URL."
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))

    def check_health(self) -> dict[str, Any]:
        """Call GET /health to verify backend and vector store readiness."""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError as exc:
            raise APIError(
                f"Cannot connect to the backend at {self.base_url}. "
                "Make sure FastAPI (uvicorn) is running."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise APIError("Health check timed out. The backend may still be starting up.") from exc
        except requests.exceptions.RequestException as exc:
            raise APIError(f"Backend health check failed: {exc}") from exc

    def ask(self, question: str, topic: str | None = None) -> dict[str, Any]:
        """Call POST /query and return {'answer': str, 'sources': list[str]}."""
        payload: dict[str, Any] = {"question": question.strip()}
        if topic:
            payload["topic"] = topic

        try:
            response = requests.post(
                f"{self.base_url}/query",
                json=payload,
                timeout=self.timeout,
            )
        except requests.exceptions.ConnectionError as exc:
            raise APIError(
                f"Could not reach the backend API at {self.base_url}. "
                "Please verify that FastAPI is running on port 8000."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise APIError(
                "The request timed out while waiting for the local LLM. "
                "Please try again or check that Ollama is responsive."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise APIError(f"Network error while contacting backend: {exc}") from exc

        if response.status_code == 422:
            raise APIError("Please enter a valid non-empty question.")
        if response.status_code == 503:
            raise APIError("The backend is up, but the vector store or LLM is not ready yet.")
        if response.status_code >= 400:
            detail = ""
            try:
                detail = response.json().get("detail", "")
            except ValueError:
                detail = response.text
            raise APIError(f"Backend returned error {response.status_code}: {detail}")

        data = response.json()
        return {
            "answer": data.get("answer", ""),
            "sources": data.get("sources", []),
        }
