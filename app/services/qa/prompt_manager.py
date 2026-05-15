from pathlib import Path
from typing import Dict
from app.core.logging import get_logger
from app.config import settings
import yaml
from langchain_classic.prompts import PromptTemplate

logger = get_logger(__name__)


class PromptNotFound(Exception):
    """exception when requested prompt is not found in local file sytem"""


class PromptManager:
    """
    loads and caches prompt templates from local yml directory
    """

    def __init__(self, dir: str):

        self.prompt_dir = Path(dir)
        logger.info(
            f"prompt dir variables self:{self.prompt_dir} dir[{dir},settings.dir[{settings.prompts_dir}]"
        )
        self._cache: Dict[str, PromptTemplate] = {}

    def get_prompt(self, prompt_name: str) -> PromptTemplate:
        if prompt_name and prompt_name in self._cache:
            return self._cache[prompt_name]

        file_path = self.prompt_dir / f"{prompt_name}.yaml"
        if not file_path.exists():
            raise PromptNotFound(f"Prompt file not found: {file_path.absolute()}!!")

        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        template = PromptTemplate.from_template(data["prompt"])

        template.metadata = {
            "version": data.get("version"),
            "name": data.get("name"),
            "description": data.get("description", ""),
        }

        self._cache[prompt_name] = template

        logger.info("laoded prompt {prompt_name} (v{data.get('version')})")

        return template

    def clear_cache(self):
        """clear local cache"""
        self._cache.clear()
