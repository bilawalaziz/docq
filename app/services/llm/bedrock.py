import asyncio

import boto3
from botocore.config import Config

from app.config import settings
from app.core.logging import get_logger
from app.services.llm.base import LLMProvider

logger = get_logger(__name__)


def build_bedrock_client(endpoint_url: str | None = None):
    """Build a bedrock-runtime client, targeting the local shim when configured."""
    endpoint_url = endpoint_url or settings.bedrock_endpoint_url
    kwargs = {
        "region_name": settings.bedrock_region,
        "config": Config(
            connect_timeout=5,
            read_timeout=settings.bedrock_read_timeout,
            retries={"max_attempts": 2},
        ),
    }
    if endpoint_url:
        # The shim does not verify SigV4, but botocore still requires credentials
        # to sign the request. Against real AWS these stay unset so botocore falls
        # back to its default resolution chain (env, instance role, SSO).
        kwargs["endpoint_url"] = endpoint_url
        kwargs["aws_access_key_id"] = settings.bedrock_access_key or "local"
        kwargs["aws_secret_access_key"] = settings.bedrock_secret_key or "local"
    return boto3.client("bedrock-runtime", **kwargs)


class BedrockProvider(LLMProvider):
    def __init__(self, model_id: str, client=None):
        self._model = model_id
        self._client = client if client is not None else build_bedrock_client()

    async def generate(self, prompt, **kwargs):
        response = await asyncio.to_thread(
            self._client.converse,
            modelId=self._model,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, **kwargs},
        )
        answer = response["output"]["message"]["content"][0]["text"]
        usage, metadata = self.extract_bedrock_usage_metadata(response)
        return answer, usage, metadata

    def extract_bedrock_usage_metadata(self, response: dict) -> tuple[dict, dict]:
        usage = response.get("usage", {})
        usage_details = {
            "input": usage.get("inputTokens", 0),
            "output": usage.get("outputTokens", 0),
            "total": usage.get("totalTokens", 0),
        }
        metadata = {
            "stop_reason": response.get("stopReason"),
            "latency_ms": response.get("metrics", {}).get("latencyMs"),
        }
        logger.info(f"LLM USAGE: [{usage_details}]")
        return usage_details, metadata

    @property
    def model_name(self):
        return self._model
