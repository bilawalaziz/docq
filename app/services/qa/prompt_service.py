import time

from typing import Any, Dict, List
from langfuse import observe
from langchain_core.prompts import PromptTemplate

from app.core.logging import get_logger
from app.config import settings

from app.services.qa.prompt_manager import PromptManager

logger = get_logger(__name__)


class PromptService:
    def __init__(self, retriever, prompt_manager: PromptManager):
        self.retriever = retriever
        self.prompt_manager = prompt_manager
        self._client = self.prompt_manager._langfuse_client

    @observe
    async def create_prompt(
        self,
        prompt: str,
        prompt_name: str,
        prompt_labels: list[str] = None,
        prompt_metadata: dict[str, Any] = None,
        trace_id: str = None,
    ) -> PromptTemplate:
        start = time.time()
        logger.info(
            f"DEBUG results prompt_text len: {prompt}, prompt_name: {prompt_name}, prompt_labels: {prompt_labels}"
        )
        if not prompt_labels:
            prompt_labels = prompt_labels.append([settings.prompt_label])
        if not prompt_metadata:
            prompt_metadata.update({"prompt_cache_ttl": settings.prompt_cache_ttl})

        prompt_template = self._create_and_store_prompt(
            prompt, prompt_name, prompt_labels, prompt_metadata
        )
        elapsed = (time.time() - start) * 1000
        logger.info(f"DEBUG prompt creation took : {elapsed - start} seconds.")
        return prompt_template

    def _create_and_store_prompt(
        self,
        prompt: str,
        name: str,
        labels: List[str] = None,
        config: Dict[str, Any] = None,
    ) -> PromptTemplate:
        """create prompt template and update cache store"""
        try:
            lf_prompt = self._client.create_prompt(
                name=name, prompt=prompt, labels=labels, config=config, type="text"
            )
            template: PromptTemplate = PromptTemplate.from_template(lf_prompt)
            signature = self.prompt_manager.create_hmac(template)

            template.metadata.update(
                {
                    "version": lf_prompt.version,
                    "name": lf_prompt.name,
                    "config": lf_prompt.config,
                    "source": "langfuse",
                    "lf_prompt": lf_prompt,
                    "signature": signature,
                }
            )
            self.prompt_manager.update_cahce(name, template)
            return template
        except Exception as e:
            logger.warning(f"prompt creation failed {e}")

    def clear_cache(self):
        """clear local cache"""
        try:
            self.prompt_manager.clear_cache()
        except Exception as e:
            logger.warning(f"prompt cache clearing failed {e}")
            raise e

    @property
    def client(self):
        return self._client
