import hashlib
import hmac
import json
import time
import yaml
from pathlib import Path
from typing import Dict, Optional
from langchain_classic.prompts import PromptTemplate
from langfuse import Langfuse
from app.core.logging import get_logger
from app.config import settings

logger = get_logger(__name__)


class PromptNotFound(Exception):
    """exception when requested prompt is not found in local file sytem"""


class PromptManager:
    """
    loads and caches prompt templates from local yml directory
    """

    def __init__(self, dir: str, langfuse_client: Langfuse = None, cache_ttl: int = 0):

        self.prompt_dir = Path(dir)
        self._cache: Dict[str, tuple[float, PromptTemplate]] = {}
        self._langfuse_client: Langfuse = langfuse_client
        self._prompt_cache_ttl = cache_ttl

    def get_prompt(self, prompt_name: str) -> PromptTemplate:
        source = settings.prompt_source.lower()
        if source == "langfuse":
            cached = self._cache.get(prompt_name)
            if cached and self._prompt_cache_ttl > 0:
                ts, template = cached
                if time.time() - ts < self._prompt_cache_ttl:
                    logger.warning(f"template [{prompt_name}] loaded from local cache.")
                    return template

            template = self._load_from_langfuse(prompt_name)
            if template is not None:
                if self._prompt_cache_ttl > 0:
                    self._cache[prompt_name] = (time.time(), template)
                return template
            logger.warning("falling back to file for prompt templates.")

        if prompt_name and prompt_name in self._cache and source == "file":
            _, template = self._cache[prompt_name]
            logger.warning(
                f"file based template [{prompt_name}] loaded from local cache."
            )
            return template

        template = self._load_from_file(prompt_name)
        logger.info(f"laoded prompt {prompt_name}")
        return template

    def _load_from_file(self, prompt_name: str) -> PromptTemplate:
        file_path = self.prompt_dir / f"{prompt_name}.yaml"
        if not file_path.exists():
            raise PromptNotFound(f"Prompt file not found: {file_path.absolute()}!!")

        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        template = PromptTemplate.from_template(data["prompt"])
        signature = self.create_hmac(template)
        template.metadata = {
            "version": data.get("version"),
            "name": data.get("name"),
            "description": data.get("description", ""),
            "source": "file",
            "signature": signature,
        }

        self._cache[prompt_name] = (time.time(), template)

        logger.info(f"Loaded prompt '{prompt_name}' from file (v{data.get('version')})")

        return template

    def _load_from_langfuse(self, prompt_name: str) -> PromptTemplate:
        if not settings.langfuse_enabled:
            return None
        try:
            client = self._get_langfuse_client()
            if client is None:
                return None
            lf_prompt = client.get_prompt(name=prompt_name, label=settings.prompt_label)
            if lf_prompt is None:
                logger.warning(f"prompt {prompt_name} not found in langfuse!")
                return None

            template = PromptTemplate.from_template(lf_prompt.get_langchain_prompt())

            signature = self.create_hmac(template.dict())
            template.metadata = {
                "version": lf_prompt.version,
                "name": lf_prompt.name,
                "config": lf_prompt.config,
                "source": "langfuse",
                "lf_prompt": lf_prompt,
                "signature": signature,
            }
            logger.info(
                f"Loaded prompt '{prompt_name}' from Langfuse (v{lf_prompt.version})"
            )
            return template
        except Exception as e:
            logger.exception(
                f"exception occurred while loading prompt {prompt_name} template from langfuse."
            )

    def _get_langfuse_client(self) -> Optional[Langfuse]:
        if self._langfuse_client is not None:
            return self._langfuse_client
        from langfuse import get_client

        return get_client()

    def clear_cache(self):
        """clear local cache"""
        self._cache.clear()

    def get_cache(self):
        """return current instance of cache"""
        return self._cache

    def update_cahce(self, name: str, template: PromptTemplate):
        cached = self._cache.get(name)
        if cached:
            self._cache.update(name, (time.time(), template))
            logger.info(f"Cache is updated with new prompt template: {name}.")
        else:
            self._cache[name] = (time.time(), template)
            logger.info(f"New prompt template: {name} is stored in cache.")

    def create_hmac(self, template: PromptTemplate, secret_key: str = None) -> str:
        """Create signature for prompt template"""
        try:
            if not secret_key:
                secret_key = settings.langfuse_secret_key
            template_json = json.dumps(
                template.dict(), sort_keys=True, separators=(",", ":")
            )

            signature = hmac.new(
                secret_key.encode("utf-8"),
                template_json.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()

            return signature
        except Exception as e:
            logger.warning(f" exception occurred while creating signature {e}")
            return None

    def _validate_hmac(
        self, template: PromptTemplate, signature: str, secret_key: str = None
    ) -> bool:
        """Validate signature of prompt template"""
        if not secret_key:
            secret_key = settings.langfuse_secret_key
        expected_signature = self.create_hmac(template, secret_key)
        return hmac.compare_digest(expected_signature, signature)
