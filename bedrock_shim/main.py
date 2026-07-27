"""Bedrock Runtime Converse API emulator backed by a local Ollama server.

Lets DocQ exercise the real boto3 bedrock-runtime code path in development:
point BEDROCK_ENDPOINT_URL at this service instead of AWS.
"""

import os
import time

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
REQUEST_TIMEOUT = float(os.getenv("SHIM_TIMEOUT_SECONDS", "120"))

app = FastAPI(title="bedrock-shim", version="1.0.0")


class ContentBlock(BaseModel):
    text: str | None = None


class Message(BaseModel):
    role: str
    content: list[ContentBlock]


class InferenceConfig(BaseModel):
    temperature: float | None = None
    maxTokens: int | None = None
    topP: float | None = None


class ConverseRequest(BaseModel):
    messages: list[Message]
    system: list[ContentBlock] | None = None
    inferenceConfig: InferenceConfig | None = None


def _flatten_prompt(req: ConverseRequest) -> str:
    parts = []
    if req.system:
        parts.extend(block.text for block in req.system if block.text)
    for message in req.messages:
        for block in message.content:
            if block.text:
                parts.append(block.text)
    return "\n\n".join(parts)


def _ollama_options(config: InferenceConfig | None) -> dict:
    if config is None:
        return {}
    options = {}
    if config.temperature is not None:
        options["temperature"] = config.temperature
    if config.maxTokens is not None:
        options["num_predict"] = config.maxTokens
    if config.topP is not None:
        options["top_p"] = config.topP
    return options


# Bedrock reports stop reasons as an enum; Ollama uses its own vocabulary.
_STOP_REASONS = {"stop": "end_turn", "length": "max_tokens"}


@app.post("/model/{model_id:path}/converse")
async def converse(model_id: str, req: ConverseRequest):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": _flatten_prompt(req),
        "stream": False,
        "options": _ollama_options(req.inferenceConfig),
    }

    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            response = await client.post(f"{OLLAMA_HOST}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502, detail=f"upstream ollama request failed: {exc}"
        ) from exc

    latency_ms = int((time.monotonic() - start) * 1000)
    input_tokens = data.get("prompt_eval_count", 0)
    output_tokens = data.get("eval_count", 0)

    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": data.get("response", "")}],
            }
        },
        "stopReason": _STOP_REASONS.get(data.get("done_reason"), "end_turn"),
        "usage": {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "totalTokens": input_tokens + output_tokens,
        },
        "metrics": {"latencyMs": latency_ms},
    }


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{OLLAMA_HOST}/api/tags")
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"ollama unreachable: {exc}") from exc
    return {"status": "OK"}
