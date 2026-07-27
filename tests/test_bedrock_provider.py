import pytest

from app.services.llm.bedrock import BedrockProvider

CONVERSE_RESPONSE = {
    "output": {"message": {"role": "assistant", "content": [{"text": "42"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 11, "outputTokens": 3, "totalTokens": 14},
    "metrics": {"latencyMs": 250},
}


class FakeBedrockClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.mark.anyio
async def test_generate_returns_answer_usage_and_metadata():
    client = FakeBedrockClient(CONVERSE_RESPONSE)
    provider = BedrockProvider(model_id="test-model", client=client)

    answer, usage, metadata = await provider.generate("what is the answer?")

    assert answer == "42"
    assert usage == {"input": 11, "output": 3, "total": 14}
    assert metadata == {"stop_reason": "end_turn", "latency_ms": 250}


@pytest.mark.anyio
async def test_generate_sends_converse_shaped_request():
    client = FakeBedrockClient(CONVERSE_RESPONSE)
    provider = BedrockProvider(model_id="test-model", client=client)

    await provider.generate("hello")

    assert client.calls[0]["modelId"] == "test-model"
    assert client.calls[0]["messages"] == [
        {"role": "user", "content": [{"text": "hello"}]}
    ]


def test_missing_usage_fields_default_to_zero():
    provider = BedrockProvider(model_id="test-model", client=FakeBedrockClient({}))

    usage, metadata = provider.extract_bedrock_usage_metadata({})

    assert usage == {"input": 0, "output": 0, "total": 0}
    assert metadata == {"stop_reason": None, "latency_ms": None}
