"""Generate a golden question set from the ingested corpus using an LLM.

Two things matter beyond "ask an LLM for questions":

1. Chunk ids are recorded. Without them there is no ground truth to score
   retrieval against, only free text.
2. Questions are checked for lexical overlap with their source chunk. An LLM
   shown a chunk tends to paraphrase its wording, which produces questions that
   keyword search can answer trivially. Those questions make BM25 look strong
   and leave a reranker nothing to improve, so the eval cannot distinguish
   retrieval strategies. High-overlap questions are regenerated, then dropped.
"""

import re
from dataclasses import dataclass

from app.config import settings
from app.core.logging import get_logger
from evals.corpus import ChunkRow, fetch_document_chunks, fetch_document_ids, fetch_fingerprint
from evals.schema import GoldenDataset, GoldenItem

logger = get_logger(__name__)

PROMPT_VERSION = "qa-gen-v2-paraphrased"
MIN_CHUNK_LENGTH = 200
# Gate on copied phrases rather than shared words; see phrase_overlap.
PHRASE_LENGTH = 3
MAX_PHRASE_OVERLAP = 0.25
# Each retry gets a hotter sample; at temperature 0 a retry is a no-op.
RETRY_TEMPERATURES = (0.2, 0.8, 1.0)
MAX_ATTEMPTS = len(RETRY_TEMPERATURES)

# Words too common to indicate that a question copied the source text.
_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how
in into is it its of on or that the their there these this to was were what when
where which who why will with would you your
""".split())

_WORD = re.compile(r"[a-z0-9]+")

# A question pointing at "the document" is unanswerable without already knowing
# which document, so it cannot test retrieval.
#
# Two tiers, because the same word is referential or not depending on what
# precedes it. "The passage" is always a pointer back at the source. "The
# context" usually is not — "a Skill in the context of Claude" names its subject
# — and only becomes one when a deictic qualifier is attached, as in "the given
# context". Treating the second group like the first threw away good questions;
# ignoring it kept "in the provided conversation", which retrieval cannot answer
# because the conversation was never named.
_DEICTIC = r"(?:given|provided|following|above|preceding|attached|accompanying)"
_REFERENTIAL = re.compile(
    # Pointers at the source itself, qualified or not.
    rf"\bth(?:is|ese|ose|e)\s+(?:{_DEICTIC}\s+)?"
    r"(?:passage|text|document|report|article|excerpt|chapter|section|page"
    r"|snippet|table|figure|chart|message)s?\b"
    # Ordinary nouns that only point backwards once qualified.
    rf"|\bth(?:is|ese|ose|e)\s+{_DEICTIC}\s+"
    r"(?:context|conversation|scenario|analysis|study|dataset|example)s?\b"
    r"|\bthe\s+author\b",
    re.IGNORECASE,
)
MIN_QUESTION_WORDS = 3


def is_referential(question: str) -> bool:
    """Whether the question refers to the source instead of its subject."""
    return bool(_REFERENTIAL.search(question or ""))


def is_too_vague(question: str) -> bool:
    return len(content_words(question)) < MIN_QUESTION_WORDS

QA_GENERATION_PROMPT = """Read the passage below, then write ONE question that a
person searching for this information would type, plus its answer.

Rules for the question:
- Use your own words. Do not reuse distinctive phrases from the passage.
- Name the actual subject matter. Never say "the passage", "the text",
  "the document", "this report", "these articles" or "the author".
- It must be specific enough that only this passage answers it.
- Ask about the subject itself, not about how the information is presented.

Respond in exactly this format:
Question: <your question>
Answer: <your answer>

Passage:
{chunk_text}"""


def content_words(text: str) -> set[str]:
    return {
        word
        for word in _WORD.findall((text or "").lower())
        if word not in _STOPWORDS and len(word) > 2
    }


def lexical_overlap(question: str, chunk_text: str) -> float:
    """Fraction of the question's content words that also appear in the chunk.

    Reported for visibility, but not used as the gate: a question about
    "Claude Code" has to contain the words "Claude Code", so single-word
    overlap cannot separate naming the subject from copying the wording.
    """
    question_words = content_words(question)
    if not question_words:
        return 0.0
    return len(question_words & content_words(chunk_text)) / len(question_words)


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = [w for w in _WORD.findall((text or "").lower()) if w not in _STOPWORDS]
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def phrase_overlap(question: str, chunk_text: str, n: int = PHRASE_LENGTH) -> float:
    """Fraction of the question's n-word phrases lifted verbatim from the chunk.

    This is the real signal for "the model paraphrased the passage back at us".
    Sharing topic words is fine and unavoidable; sharing whole phrases means
    keyword search will find the chunk without doing anything clever.
    """
    question_ngrams = _ngrams(question, n)
    if not question_ngrams:
        return 0.0
    return len(question_ngrams & _ngrams(chunk_text, n)) / len(question_ngrams)


def parse_qa_response(raw: str) -> tuple[str | None, str | None]:
    """Extract 'Question:' and 'Answer:' lines from the model output."""
    question = answer = None
    for line in (raw or "").splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith("question:") and question is None:
            question = stripped.split(":", 1)[1].strip()
        elif lowered.startswith("answer:") and answer is None:
            answer = stripped.split(":", 1)[1].strip()
    return (question, answer) if question and answer else (None, None)


def select_chunks(chunks: list[ChunkRow], per_doc: int) -> list[ChunkRow]:
    """Spread the sample across the document instead of taking the first N.

    The opening chunks of a PDF are usually title pages and tables of contents,
    which make poor questions.
    """
    usable = [c for c in chunks if len(c.text.strip()) >= MIN_CHUNK_LENGTH]
    if len(usable) <= per_doc:
        return usable
    step = len(usable) / per_doc
    return [usable[int(i * step)] for i in range(per_doc)]


@dataclass
class GenerationStats:
    generated: int = 0
    skipped_short: int = 0
    skipped_parse: int = 0
    skipped_overlap: int = 0
    skipped_unusable: int = 0
    llm_errors: int = 0
    regenerated: int = 0

    def summary(self) -> str:
        return (
            f"generated={self.generated} regenerated={self.regenerated} "
            f"skipped_overlap={self.skipped_overlap} skipped_unusable={self.skipped_unusable} "
            f"skipped_parse={self.skipped_parse} skipped_short={self.skipped_short} "
            f"llm_errors={self.llm_errors}"
        )


async def _generate_one(llm, chunk: ChunkRow, stats: GenerationStats):
    """Ask for a question, retrying while it copies the passage's wording."""
    prompt = QA_GENERATION_PROMPT.format(chunk_text=chunk.text)
    best = None

    for attempt in range(MAX_ATTEMPTS):
        try:
            # Providers default to temperature 0, which would make every retry
            # return the identical question. Loosen it as attempts progress.
            raw, _usage, _metadata = await llm.generate(
                prompt, temperature=RETRY_TEMPERATURES[attempt]
            )
        except Exception as exc:
            logger.warning("llm generation failed", chunk_id=chunk.chunk_id, error=str(exc))
            stats.llm_errors += 1
            return None

        question, answer = parse_qa_response(raw)
        if not question:
            stats.skipped_parse += 1
            continue

        if is_referential(question) or is_too_vague(question):
            stats.skipped_unusable += 1
            continue

        copied = phrase_overlap(question, chunk.text)
        if best is None or copied < best[3]:
            best = (question, answer, lexical_overlap(question, chunk.text), copied)
        if copied <= MAX_PHRASE_OVERLAP:
            if attempt:
                stats.regenerated += 1
            return best

    if best:
        logger.info(
            "question kept copying phrases from the source, dropping it",
            chunk_id=chunk.chunk_id,
            phrase_overlap=round(best[3], 2),
        )
    stats.skipped_overlap += 1
    return None


async def generate_dataset(
    per_doc: int = 3, llm=None, model: str | None = None
) -> GoldenDataset:
    from app.services.llm.ollama import OllamaProvider

    # Question quality tracks model capability closely: small models leak the
    # instructions into the question and ignore the paraphrase rule.
    llm = llm or OllamaProvider(
        host=settings.ollama_host, model=model or settings.ollama_model
    )
    document_ids = await fetch_document_ids()
    if not document_ids:
        raise RuntimeError("no ingested documents found; upload and process a PDF first")

    logger.info("generating golden set", documents=len(document_ids), per_doc=per_doc)
    stats = GenerationStats()
    items: list[GoldenItem] = []

    for document_id in document_ids:
        chunks = await fetch_document_chunks(document_id)
        selected = select_chunks(chunks, per_doc)
        stats.skipped_short += len(chunks) - len(
            [c for c in chunks if len(c.text.strip()) >= MIN_CHUNK_LENGTH]
        )

        for chunk in selected:
            result = await _generate_one(llm, chunk, stats)
            if result is None:
                continue
            question, answer, overlap, copied = result
            items.append(
                GoldenItem(
                    id=f"q-{len(items) + 1:04d}",
                    question=question,
                    ground_truth_answer=answer or "",
                    relevant_chunk_ids=[chunk.chunk_id],
                    relevant_document_ids=[chunk.document_id],
                    ground_truth_contexts=[chunk.text],
                    source={
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "filename": chunk.filename,
                        "lexical_overlap": round(overlap, 3),
                        "phrase_overlap": round(copied, 3),
                    },
                    tags=["auto-generated"],
                )
            )
            stats.generated += 1

    logger.info("golden set generation complete", summary=stats.summary())
    if len(items) < 30:
        logger.warning(
            "golden set is small; metric differences between configurations will "
            "not be statistically meaningful",
            n_items=len(items),
        )

    return GoldenDataset(
        generator={
            "llm": getattr(llm, "model_name", "unknown"),
            "chunks_per_doc": per_doc,
            "prompt_version": PROMPT_VERSION,
            "max_phrase_overlap": MAX_PHRASE_OVERLAP,
            "stats": stats.__dict__,
        },
        corpus_fingerprint=await fetch_fingerprint(),
        items=items,
    )
