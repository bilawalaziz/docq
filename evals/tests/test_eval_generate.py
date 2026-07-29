import pytest

from evals.corpus import ChunkRow, RelevanceIndex, content_key
from evals.generate import (
    GenerationStats,
    _generate_one,
    is_referential,
    is_too_vague,
    lexical_overlap,
    phrase_overlap,
    parse_qa_response,
    select_chunks,
)

CHUNK_TEXT = (
    "Remote worker fraud: how North Korean IT workers are scaling fraudulent "
    "employment with artificial intelligence assistance across multiple companies."
)


class TestLexicalOverlap:
    def test_copied_question_scores_high(self):
        # The failure mode we are filtering out: the question restates the chunk.
        copied = "How are North Korean IT workers scaling fraudulent employment?"
        assert lexical_overlap(copied, CHUNK_TEXT) == pytest.approx(1.0)

    def test_paraphrased_question_scores_low(self):
        paraphrased = "Who is faking remote jobs to earn money overseas?"
        assert lexical_overlap(paraphrased, CHUNK_TEXT) < 0.5

    def test_stopwords_do_not_count_as_overlap(self):
        assert lexical_overlap("What is the of and to?", CHUNK_TEXT) == 0.0

    def test_empty_question_is_zero(self):
        assert lexical_overlap("", CHUNK_TEXT) == 0.0


class TestPhraseOverlap:
    def test_copied_phrasing_scores_high(self):
        copied = "How are North Korean IT workers scaling fraudulent employment?"
        assert phrase_overlap(copied, CHUNK_TEXT) > 0.25

    def test_naming_the_subject_is_not_penalised(self):
        # Every word here appears in the chunk, but no phrase is lifted from it.
        # This is the case unigram overlap gets wrong.
        question = "Which country's workers used artificial intelligence for fraud?"
        assert lexical_overlap(question, CHUNK_TEXT) > 0.5
        assert phrase_overlap(question, CHUNK_TEXT) <= 0.25

    def test_unrelated_question_is_zero(self):
        assert phrase_overlap("How do I bake sourdough bread?", CHUNK_TEXT) == 0.0

    def test_question_shorter_than_the_window_is_zero(self):
        assert phrase_overlap("Why fraud?", CHUNK_TEXT) == 0.0


class TestQualityGates:
    @pytest.mark.parametrize(
        "question",
        [
            "What is the main focus of these articles?",
            "What does the passage say about fraud?",
            "According to this document, who was involved?",
            "What is the author's view?",
            "What are the outcomes at each phase, as summarized in the table?",
            "How should one join the team, as mentioned in the message?",
        ],
    )
    def test_rejects_questions_that_point_at_the_source(self, question):
        # Unanswerable unless you already know which document is meant, so it
        # cannot test retrieval.
        assert is_referential(question)

    @pytest.mark.parametrize(
        "question",
        [
            "How was the stolen data organized in the given scenario?",
            "What is disclosed if there is non-payment in the given context?",
            "Which occupational task is performed in the provided conversation?",
            "How are tasks classified in the given passage?",
        ],
    )
    def test_rejects_ordinary_nouns_once_they_point_backwards(self, question):
        # "Context" and "conversation" are only referential when a deictic
        # qualifier attaches them to the source. These all came out of a real
        # generation run and survived the first version of the screen.
        assert is_referential(question)

    @pytest.mark.parametrize(
        "question",
        [
            "Which banks partnered with Anthropic for underwriting?",
            "How do North Korean operatives obtain remote jobs?",
            "What is a Skill in the context of Claude, and why is it valuable?",
            "What are MCP Connectors in the context of Claude?",
            "What percentage of the conversations were classified as automation?",
            "What is the August 2025 Threat Intelligence Report about?",
        ],
    )
    def test_accepts_subject_matter_questions(self, question):
        # The last four are the reason the screen is two-tiered: each names its
        # subject with a noun the blunt version would have read as a pointer.
        assert not is_referential(question)

    def test_rejects_questions_with_too_little_substance(self):
        assert is_too_vague("What is it?")
        assert is_too_vague("What happened there?")

    def test_keeps_short_but_specific_questions(self):
        assert not is_too_vague("Who is faking remote jobs?")
        assert not is_too_vague("Which banks partnered with Anthropic for underwriting?")


class TestParsing:
    def test_extracts_question_and_answer(self):
        raw = "Question: What happened?\nAnswer: Something did."
        assert parse_qa_response(raw) == ("What happened?", "Something did.")

    def test_tolerates_surrounding_noise(self):
        raw = "Sure!\n\nQuestion: What happened?\nAnswer: Something did.\n\nHope that helps"
        assert parse_qa_response(raw) == ("What happened?", "Something did.")

    def test_case_insensitive_labels(self):
        assert parse_qa_response("question: A?\nanswer: B") == ("A?", "B")

    @pytest.mark.parametrize("raw", ["", "no labels here", "Question: only a question"])
    def test_incomplete_output_returns_none(self, raw):
        assert parse_qa_response(raw) == (None, None)


class TestChunkSelection:
    def _chunks(self, n, length=500):
        return [
            ChunkRow(chunk_id=f"c{i}", document_id="d1", chunk_index=i, text="x" * length)
            for i in range(n)
        ]

    def test_drops_chunks_that_are_too_short(self):
        chunks = self._chunks(2) + [
            ChunkRow(chunk_id="tiny", document_id="d1", chunk_index=9, text="hi")
        ]
        assert "tiny" not in {c.chunk_id for c in select_chunks(chunks, 3)}

    def test_spreads_selection_across_the_document(self):
        # Not the first three: opening chunks are usually title pages and TOCs.
        selected = select_chunks(self._chunks(30), 3)
        assert [c.chunk_index for c in selected] == [0, 10, 20]

    def test_returns_everything_when_fewer_than_requested(self):
        assert len(select_chunks(self._chunks(2), 5)) == 2


class FakeLLM:
    """Returns queued responses in order."""

    model_name = "fake-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.temperatures = []

    async def generate(self, prompt, **kwargs):
        self.calls += 1
        self.temperatures.append(kwargs.get("temperature"))
        return self.responses.pop(0), {}, {}


@pytest.mark.anyio
class TestGenerateOne:
    chunk = ChunkRow(chunk_id="c1", document_id="d1", chunk_index=0, text=CHUNK_TEXT)

    async def test_accepts_a_paraphrased_question(self):
        llm = FakeLLM(["Question: Who is faking remote jobs?\nAnswer: Overseas workers."])
        stats = GenerationStats()

        question, answer, overlap, copied = await _generate_one(llm, self.chunk, stats)

        assert question == "Who is faking remote jobs?"
        assert overlap < 0.5
        assert llm.calls == 1

    async def test_retries_when_the_question_copies_the_source(self):
        llm = FakeLLM([
            "Question: How are North Korean IT workers scaling fraudulent employment?\nAnswer: x",
            "Question: Who is faking remote jobs overseas?\nAnswer: y",
        ])
        stats = GenerationStats()

        question, _answer, _overlap, _copied = await _generate_one(llm, self.chunk, stats)

        assert llm.calls == 2
        assert stats.regenerated == 1
        assert question == "Who is faking remote jobs overseas?"

    async def test_retries_raise_the_temperature(self):
        # Providers default to temperature 0, so a retry at the same setting
        # would return the identical question and never escape the overlap gate.
        copied = "Question: How are North Korean IT workers scaling fraudulent employment?\nAnswer: x"
        llm = FakeLLM([copied] * 3)

        await _generate_one(llm, self.chunk, GenerationStats())

        assert llm.temperatures == sorted(set(llm.temperatures))
        assert llm.temperatures[0] < llm.temperatures[-1]

    async def test_drops_the_item_when_every_attempt_copies(self):
        copied = "Question: How are North Korean IT workers scaling fraudulent employment?\nAnswer: x"
        llm = FakeLLM([copied] * 3)
        stats = GenerationStats()

        assert await _generate_one(llm, self.chunk, stats) is None
        assert stats.skipped_overlap == 1

    async def test_llm_failure_is_recorded_not_raised(self):
        class BrokenLLM:
            model_name = "broken"

            async def generate(self, prompt, **kwargs):
                raise RuntimeError("ollama down")

        stats = GenerationStats()
        assert await _generate_one(BrokenLLM(), self.chunk, stats) is None
        assert stats.llm_errors == 1


class TestRelevanceIndex:
    def _index(self):
        chunks = [
            ChunkRow(chunk_id="a", document_id="d1", chunk_index=0, text="same text"),
            ChunkRow(chunk_id="b", document_id="d2", chunk_index=0, text="Same   TEXT "),
            ChunkRow(chunk_id="c", document_id="d1", chunk_index=1, text="different"),
        ]
        return RelevanceIndex.from_chunks(chunks)

    def test_groups_duplicate_content_across_documents(self):
        assert self._index().n_duplicate_groups == 1

    def test_expand_marks_every_copy_relevant(self):
        # Retrieving the other copy of the right text is a hit, not a miss.
        assert set(self._index().expand(["a"])) == {"a", "b"}

    def test_canonicalize_collapses_duplicates_in_a_ranking(self):
        # Otherwise 2 of 3 slots hold identical text and precision looks better.
        assert self._index().canonicalize(["a", "b", "c"]) == ["a", "c"]

    def test_canonicalize_keeps_the_best_ranked_copy(self):
        assert self._index().canonicalize(["b", "a"]) == ["b"]

    def test_unknown_ids_pass_through(self):
        assert self._index().expand(["zzz"]) == ["zzz"]

    def test_content_key_ignores_whitespace_and_case(self):
        assert content_key("Hello   World") == content_key("hello world")
