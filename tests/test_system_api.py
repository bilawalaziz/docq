import pytest
from httpx import ASGITransport, AsyncClient

from app.main import create_app


@pytest.fixture
def app():
    return create_app()


@pytest.mark.anyio
async def test_config_reports_the_active_stack(app, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "retriever", "hybrid")
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "llama3.2:1b")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/config")

    assert response.status_code == 200
    body = response.json()
    assert body["retriever"] == "hybrid"
    assert body["llm_provider"] == "ollama"
    # The model shown must match the selected provider, not another one's setting.
    assert body["llm_model"] == "llama3.2:1b"


@pytest.mark.anyio
async def test_config_model_follows_the_selected_provider(app, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "llm_provider", "bedrock")
    monkeypatch.setattr(settings, "bedrock_model_id", "anthropic.claude-x")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/config")).json()

    assert body["llm_model"] == "anthropic.claude-x"


@pytest.mark.anyio
async def test_config_reports_reranker_off_as_null(app, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "reranker_model", "")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/config")).json()

    assert body["reranker_model"] is None
