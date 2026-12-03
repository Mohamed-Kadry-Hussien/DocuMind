from fastapi.testclient import TestClient

from app.main import app


class FakeRetrievalService:
    is_ready = True

    def retrieve(self, query: str, top_k: int | None = None, topic: str | None = None) -> list[dict]:
        return [
            {
                "text": "TCP establishes a connection using a three-way handshake: SYN, SYN-ACK, and ACK.",
                "source": "computer_network_introduction.pdf",
                "topic": "computer_networks",
                "chapter": "Chapter 6",
                "section": "6.5 TCP",
                "page": 120,
                "score": 0.91,
            }
        ]


class FakeGenerationService:
    is_ready = True

    def generate(self, question: str, chunks: list[dict]) -> tuple[str, list[str]]:
        return (
            "TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish a connection "
            "[Source: computer_network_introduction.pdf, p. 120].",
            ["computer_network_introduction.pdf — 6.5 TCP (p. 120)"],
        )


def _attach_fake_services() -> None:
    app.state.retrieval = FakeRetrievalService()
    app.state.generation = FakeGenerationService()


def test_health_endpoint():
    _attach_fake_services()
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["vector_store_loaded"] is True
    assert body["llm_ready"] is True


def test_query_happy_path():
    _attach_fake_services()
    client = TestClient(app)

    response = client.post(
        "/query",
        json={"question": "How does the TCP three-way handshake work?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert "answer" in body and len(body["answer"]) > 0
    assert "sources" in body and isinstance(body["sources"], list)
    assert len(body["sources"]) == 1


def test_query_invalid_input_returns_422():
    _attach_fake_services()
    client = TestClient(app)

    # Missing required 'question' field
    resp_missing = client.post("/query", json={})
    assert resp_missing.status_code == 422

    # Blank 'question' string
    resp_blank = client.post("/query", json={"question": "   "})
    assert resp_blank.status_code == 422
