import httpx
import pytest
from fastapi.testclient import TestClient

import main

OLLAMA_RESPONSE = {
    "response": "the answer is 42",
    "done_reason": "stop",
    "prompt_eval_count": 12,
    "eval_count": 5,
}

CONVERSE_BODY = {
    "messages": [{"role": "user", "content": [{"text": "what is the answer?"}]}],
    "inferenceConfig": {"temperature": 0.0, "maxTokens": 256},
}


class FakeAsyncClient:
    """Stands in for httpx.AsyncClient, recording the outbound Ollama call."""

    posted = None

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json):
        FakeAsyncClient.posted = {"url": url, "json": json}
        return httpx.Response(
            200, json=OLLAMA_RESPONSE, request=httpx.Request("POST", url)
        )

    async def get(self, url):
        return httpx.Response(
            200, json={"models": []}, request=httpx.Request("GET", url)
        )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeAsyncClient)
    return TestClient(main.app)


def test_converse_returns_bedrock_shaped_response(client):
    response = client.post("/model/some.model-v1:0/converse", json=CONVERSE_BODY)

    assert response.status_code == 200
    body = response.json()
    assert body["output"]["message"]["content"][0]["text"] == "the answer is 42"
    assert body["output"]["message"]["role"] == "assistant"
    assert body["stopReason"] == "end_turn"
    assert body["usage"] == {"inputTokens": 12, "outputTokens": 5, "totalTokens": 17}
    assert "latencyMs" in body["metrics"]


def test_converse_translates_inference_config_to_ollama_options(client):
    client.post("/model/some.model-v1:0/converse", json=CONVERSE_BODY)

    sent = FakeAsyncClient.posted["json"]
    assert sent["prompt"] == "what is the answer?"
    assert sent["stream"] is False
    assert sent["options"] == {"temperature": 0.0, "num_predict": 256}


def test_system_blocks_are_prepended_to_prompt(client):
    body = {**CONVERSE_BODY, "system": [{"text": "you are terse"}]}

    client.post("/model/some.model-v1:0/converse", json=body)

    assert FakeAsyncClient.posted["json"]["prompt"].startswith("you are terse")


def test_upstream_failure_returns_502(monkeypatch):
    class FailingClient(FakeAsyncClient):
        async def post(self, url, json):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(main.httpx, "AsyncClient", FailingClient)

    response = TestClient(main.app).post(
        "/model/some.model-v1:0/converse", json=CONVERSE_BODY
    )

    assert response.status_code == 502


def test_health_ok_when_ollama_reachable(client):
    assert client.get("/health").json() == {"status": "OK"}


def test_health_503_when_ollama_unreachable(monkeypatch):
    class FailingClient(FakeAsyncClient):
        async def get(self, url):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(main.httpx, "AsyncClient", FailingClient)

    assert TestClient(main.app).get("/health").status_code == 503
