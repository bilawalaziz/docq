"""Expected values here are worked out by hand, not copied from the output.

A metric test that asserts whatever the implementation returned would pass just
as happily against an implementation that is subtly wrong.
"""

import math

import pytest

from evals.text_metrics import (
    bertscore,
    rouge_l,
    rouge_n,
    score_answers,
    tokenize,
)


class TestTokenize:
    def test_case_folds_and_drops_punctuation(self):
        assert tokenize("The cat, sat!") == ["the", "cat", "sat"]

    def test_keeps_digits(self):
        assert tokenize("section 3a") == ["section", "3a"]

    def test_empty_text(self):
        assert tokenize("   ") == []


class TestRougeN:
    def test_identical_text_scores_one(self):
        assert rouge_n("the cat sat", "the cat sat", 1).f1 == pytest.approx(1.0)

    def test_unigram_overlap(self):
        # candidate 4 tokens, reference 3, overlap {the, cat, sat} = 3
        # precision 3/4, recall 3/3 -> f1 = 2*.75*1/1.75
        score = rouge_n("the cat sat down", "the cat sat", 1)
        assert score.precision == pytest.approx(0.75)
        assert score.recall == pytest.approx(1.0)
        assert score.f1 == pytest.approx(6 / 7)

    def test_bigrams_are_stricter_than_unigrams(self):
        # Same words, different order: every unigram matches, no bigram does.
        assert rouge_n("cat the sat", "the cat sat", 1).f1 == pytest.approx(1.0)
        assert rouge_n("cat the sat", "the cat sat", 2).f1 == 0.0

    def test_repetition_is_clipped(self):
        # "cat" three times cannot claim three matches against one reference cat.
        score = rouge_n("cat cat cat", "cat", 1)
        assert score.precision == pytest.approx(1 / 3)
        assert score.recall == pytest.approx(1.0)

    def test_no_overlap_is_zero_not_undefined(self):
        assert rouge_n("alpha beta", "gamma delta", 1).f1 == 0.0

    def test_empty_reference_is_undefined(self):
        # NaN, because there was nothing to score against -- scoring it 0.0
        # would drag the average down with a question that had no answer.
        assert math.isnan(rouge_n("something", "", 1).f1)

    def test_empty_candidate_is_undefined(self):
        assert math.isnan(rouge_n("", "something", 1).f1)

    def test_text_shorter_than_n_is_undefined(self):
        assert math.isnan(rouge_n("cat", "cat", 2).f1)

    def test_rejects_non_positive_n(self):
        with pytest.raises(ValueError):
            rouge_n("a", "b", 0)


class TestRougeL:
    def test_identical_text_scores_one(self):
        assert rouge_l("the cat sat", "the cat sat").f1 == pytest.approx(1.0)

    def test_subsequence_need_not_be_contiguous(self):
        # LCS("the big cat sat", "the cat sat") = the cat sat = 3
        score = rouge_l("the big cat sat", "the cat sat")
        assert score.precision == pytest.approx(3 / 4)
        assert score.recall == pytest.approx(1.0)

    def test_order_matters(self):
        # LCS("sat cat the", "the cat sat") is 1 -- only one token can be kept
        # in order -- where ROUGE-1 would score this a perfect match.
        assert rouge_l("sat cat the", "the cat sat").f1 == pytest.approx(1 / 3)
        assert rouge_n("sat cat the", "the cat sat", 1).f1 == pytest.approx(1.0)

    def test_reordering_beats_replacing(self):
        # The property that makes ROUGE-L worth having beside ROUGE-2.
        reordered = rouge_l("sat on the mat the cat", "the cat sat on the mat")
        replaced = rouge_l("a dog barked loudly outside now", "the cat sat on the mat")
        assert reordered.f1 > replaced.f1

    def test_no_overlap_is_zero(self):
        assert rouge_l("alpha beta", "gamma delta").f1 == 0.0

    def test_empty_input_is_undefined(self):
        assert math.isnan(rouge_l("", "something").f1)
        assert math.isnan(rouge_l("something", "").f1)


def fake_encoder(vectors: dict[str, list[list[float]]]):
    """Encoder returning fixed token vectors, so the matching maths is checkable."""

    def encode(texts):
        return [vectors[text] for text in texts]

    return encode


class TestBertScore:
    def test_greedy_matching_against_known_vectors(self):
        # Candidate tokens: one aligned with reference token A, one with B.
        # Every max similarity is 1.0, so precision, recall and F1 are all 1.
        encoder = fake_encoder(
            {
                "cand": [[1.0, 0.0], [0.0, 1.0]],
                "ref": [[1.0, 0.0], [0.0, 1.0]],
            }
        )
        score = bertscore(["cand"], ["ref"], encoder)[0]
        assert score.precision == pytest.approx(1.0)
        assert score.recall == pytest.approx(1.0)

    def test_precision_and_recall_differ_with_unmatched_tokens(self):
        # Candidate has an extra token orthogonal to everything in the
        # reference: precision drops, recall stays perfect.
        encoder = fake_encoder(
            {
                "cand": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                "ref": [[1.0, 0.0, 0.0]],
            }
        )
        score = bertscore(["cand"], ["ref"], encoder)[0]
        assert score.precision == pytest.approx(0.5)
        assert score.recall == pytest.approx(1.0)

    def test_magnitude_does_not_change_the_score(self):
        # Cosine only: a token vector scaled by 10 is the same direction.
        encoder = fake_encoder({"cand": [[10.0, 0.0]], "ref": [[1.0, 0.0]]})
        assert bertscore(["cand"], ["ref"], encoder)[0].f1 == pytest.approx(1.0)

    def test_zero_vector_does_not_divide_by_zero(self):
        encoder = fake_encoder({"cand": [[0.0, 0.0]], "ref": [[1.0, 0.0]]})
        assert bertscore(["cand"], ["ref"], encoder)[0].f1 == 0.0

    def test_blank_pairs_are_undefined_and_do_not_reach_the_encoder(self):
        # The encoder would KeyError if asked for the blank pair, which is the
        # assertion: no model call is made for a question with no reference.
        encoder = fake_encoder({"cand": [[1.0, 0.0]], "ref": [[1.0, 0.0]]})
        scores = bertscore(["cand", "  "], ["ref", "ref"], encoder)
        assert scores[0].f1 == pytest.approx(1.0)
        assert math.isnan(scores[1].f1)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            bertscore(["a", "b"], ["a"], fake_encoder({}))

    def test_empty_input(self):
        assert bertscore([], [], fake_encoder({})) == []


class TestScoreAnswers:
    def test_rows_are_keyed_for_mean_metrics(self):
        encoder = fake_encoder({"the cat": [[1.0, 0.0]], "the cat sat": [[1.0, 0.0]]})
        rows = score_answers(["the cat"], ["the cat sat"], encoder)

        assert set(rows[0]) == {
            "rouge1_f",
            "rouge2_f",
            "rougeL_f",
            "bertscore_p",
            "bertscore_r",
            "bertscore_f",
        }

    def test_mean_metrics_skips_the_unscorable_question(self):
        from evals.metrics import mean_metrics

        encoder = fake_encoder({"answer": [[1.0, 0.0]], "reference": [[1.0, 0.0]]})
        rows = score_answers(["answer", "unanswered"], ["reference", ""], encoder)

        # Two questions in, but the mean is over the one that had a reference.
        assert mean_metrics(rows)["rouge1_f"] == pytest.approx(rows[0]["rouge1_f"])

    def test_bertscore_can_be_skipped(self):
        rows = score_answers(["a b"], ["a c"], encoder=None, with_bertscore=False)
        assert math.isnan(rows[0]["bertscore_f"])
        assert rows[0]["rouge1_f"] == pytest.approx(0.5)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            score_answers(["a"], [], with_bertscore=False)


class TestAgainstTheRealEncoder:
    """One end-to-end check that the local encoder is wired up correctly.

    Everything above uses fixed vectors; this is the only test that would
    notice special tokens leaking in or the model returning sentence
    embeddings instead of token ones.
    """

    def test_a_paraphrase_scores_above_an_unrelated_sentence(self):
        reference = "The tenant must give one month of written notice."
        paraphrase = "A tenant is required to provide written notice of one month."
        unrelated = "Solar panel output falls sharply in overcast weather."

        near, far = bertscore([paraphrase, unrelated], [reference, reference])

        assert near.f1 > far.f1

    def test_paraphrase_beats_rouge(self):
        # The reason this metric earns its cost: ROUGE-2 sees almost no shared
        # bigrams in a reworded sentence, BERTScore still sees the meaning.
        reference = "The tenant must give one month of written notice."
        paraphrase = "A tenant is required to provide written notice of one month."

        assert rouge_n(paraphrase, reference, 2).f1 < 0.4
        assert bertscore([paraphrase], [reference])[0].f1 > 0.7
