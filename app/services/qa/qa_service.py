import time

from typing import Any, Dict, List, Optional
from langfuse import get_client, observe
from langchain_core.prompts import PromptTemplate

from app.services.retrieval.base import ChunkResult
from app.services.text_utils import clean_text
from app.core.logging import get_logger

from app.services.guardrails.base import Guard
from app.services.llm.base import LLMProvider
from app.services.qa.prompt_manager import PromptManager, PromptNotFound

logger = get_logger(__name__)


class QAService:
    def __init__(
        self,
        retriever,
        prompt_manager: PromptManager,
        llm_provider: LLMProvider,
        input_guard: Guard | None = None,
        output_guard: Guard | None = None,
    ):
        self.retriever = retriever
        self.prompt_manager = prompt_manager
        self.llm_provider = llm_provider
        self.input_guard = input_guard
        self.output_guard = output_guard

    @observe
    async def answer_question(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] = None,
        trace_id: str = None,
    ) -> dict:
        start = time.time()

        # Screen the question before it becomes an embedding, a prompt and a
        # trace. Redactions apply to everything downstream.
        if self.input_guard is not None:
            guarded = self.input_guard.check(query)
            if guarded.violations:
                logger.warning(
                    "input guard triggered",
                    extra={
                        "violations": guarded.violations,
                        "severity": guarded.severity,
                        "blocked": guarded.blocked,
                    },
                )
            if guarded.blocked:
                return {
                    "answer": "That question could not be processed.",
                    "sources": [],
                    "processing_time_ms": (time.time() - start) * 1000,
                    "blocked": True,
                    "violations": guarded.violations,
                }
            query = guarded.text

        # Retrieve
        results = await self.retriever.retrieve(
            query, top_k=top_k, filter_doc_ids=document_ids
        )
        logger.info(
            f"DEBUG results type: {type(results)}, len: {len(results) if results else 0}, bool: {bool(results)}"
        )
        if not results:
            elapsed = (time.time() - start) * 1000
            return {
                "answer": "No relevant documents found.",
                "sources": [],
                "processing_time_ms": elapsed,
            }

        # Build context
        context = self._build_context(results)
        prompt_text, langfuse_prompt = self._build_prompt(query, context)

        answer = await self._call_llm(prompt_text, query, context, langfuse_prompt)
        answer = (
            answer.strip()
            if answer
            else "My Lord, i could not answer, i looked into whole unviverse!"
        )

        # Screen the answer. The corpus is the likely source of personal data,
        # so this is the pass that matters for a private-document product.
        if self.output_guard is not None:
            guarded = self.output_guard.check(answer)
            if guarded.violations:
                logger.warning(
                    "output guard triggered",
                    extra={
                        "violations": guarded.violations,
                        "severity": guarded.severity,
                        "blocked": guarded.blocked,
                    },
                )
            if guarded.blocked:
                return {
                    "answer": "The generated answer was withheld.",
                    "sources": [],
                    "processing_time_ms": (time.time() - start) * 1000,
                    "blocked": True,
                    "violations": guarded.violations,
                }
            answer = guarded.text

        elapsed = (time.time() - start) * 1000

        sources = self._prepare_sources(results)

        return {
            "answer": answer.strip(),
            "sources": sources,
            "processing_time_ms": elapsed,
        }

    @observe
    async def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] = None,
    ) -> dict:
        """Retrieve without generating.

        This is the same guarded question path as ``answer_question`` minus the
        LLM call. It exists for callers that are themselves a model — an MCP
        client, for instance — where generating an answer here only to hand it
        to another model wastes a generation and hides the evidence.
        """
        start = time.time()

        if self.input_guard is not None:
            guarded = self.input_guard.check(query)
            if guarded.violations:
                logger.warning(
                    "input guard triggered on search",
                    extra={
                        "violations": guarded.violations,
                        "severity": guarded.severity,
                        "blocked": guarded.blocked,
                    },
                )
            if guarded.blocked:
                return {
                    "chunks": [],
                    "processing_time_ms": (time.time() - start) * 1000,
                    "blocked": True,
                    "violations": guarded.violations,
                }
            query = guarded.text

        results = await self.retriever.retrieve(
            query, top_k=top_k, filter_doc_ids=document_ids
        )

        return {
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "score": c.score,
                    "document_id": c.document_id,
                    "document_name": c.document_name,
                    # Full text, not the 300-char preview the answer path
                    # returns: a caller with no generated answer has nothing
                    # else to reason over.
                    "text": clean_text(c.text),
                }
                for c in results
            ],
            "processing_time_ms": (time.time() - start) * 1000,
            "blocked": False,
        }

    def _build_context(self, chunks: List[ChunkResult]) -> str:
        """Format retrieved chunks into a context string."""
        parts = [f"[Source: chunk {c.chunk_id}]\n{c.text}" for c in chunks]
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, context: str) -> tuple[str, Optional[object]]:
        """get prompt template and formulate user prompt"""
        try:
            template: PromptTemplate = self.prompt_manager.get_prompt("qa-default")
        except PromptNotFound:
            logger.warning("prompt not found")
            template = self.prompt_manager.get_prompt("qa-default")
        langfuse_prompt = template.metadata.get("lf_prompt", None)
        return template.format(context=context, query=query), langfuse_prompt

    async def _call_llm(
        self,
        prompt: str,
        query: str,
        context: str,
        langfuse_prompt: Optional[object] = None,
    ) -> str:
        langfuse = get_client()
        gen_span_kwargs = {
            "as_type": "generation",
            "name": "llm-answer",
            "model": self.llm_provider.model_name,
            "input": {"query": query, "context": context, "prompt": prompt},
        }

        if langfuse_prompt is not None:
            gen_span_kwargs["prompt"] = langfuse_prompt
            logger.info(
                f"calling llm model with langfuseprompt {langfuse_prompt.is_fallback}"
            )
        with langfuse.start_as_current_observation(**gen_span_kwargs) as gen_span:
            try:
                logger.info(f"calling llm model {self.llm_provider.model_name}")
                answer, usage, metadata = await self.llm_provider.generate(prompt)
                if gen_span:
                    gen_span.update(
                        output=answer, usage_details=usage, metadata=metadata
                    )
                return answer
            except Exception as e:
                logger.exception(f"failed llm call {e}")
                error_resp = (
                    f"My Lord, my llm failed to respond, plz try later!! check {e}"
                )
                if gen_span:
                    gen_span.update(output=error_resp, status_message="error")
                return error_resp
            finally:
                if gen_span:
                    gen_span.end()

    @observe
    def _prepare_sources(self, chunks: List[ChunkResult]) -> List[Dict[str, Any]]:
        return [
            {
                "chunk_id": c.chunk_id,
                "score": c.score,
                "document_name": c.document_name,
                "text_preview": clean_text(c.text)[:300],
            }
            for c in chunks
        ]

    @property
    def client(self):
        return self._client
