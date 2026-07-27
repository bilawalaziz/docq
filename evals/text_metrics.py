"""Reference-based generation metrics: ROUGE and BERTScore.

The third scoring category in this pipeline, and the only one that compares an
answer against a written reference. Retrieval metrics say whether the right
context was found; the LLM judges say whether the answer is faithful to it;
these say how close the answer came to the wording a human wrote down.

Kept apart from `evals/metrics.py` because that module scores ranked id lists
and stays stdlib-only. The conventions carry over, though: an undefined score
is NaN rather than 0.0, so `mean_metrics` skips it instead of dragging an
average down with a question that had no reference answer to score against.

Both are implemented here rather than imported. ROUGE is a few lines of n-gram
and LCS counting, and BERTScore's greedy matching runs against the embedding
model this project already loads — which keeps evaluation local, in line with
the rest of the stack, and avoids a second 1.4GB encoder whose only job would
be scoring.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple, Protocol

# Matches the reference ROUGE implementation's tokenizer: case-folded, and
# punctuation dropped rather than treated as tokens.
_TOKEN = re.compile(r"[a-z0-9]+")


class Score(NamedTuple):
    precision: float
    recall: float
    f1: float


UNDEFINED = Score(math.nan, math.nan, math.nan)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _f1(precision: float, recall: float) -> float:
    # Zero overlap is a real score of 0.0, not an undefined one: the answer and
    # the reference genuinely share nothing.
    if precision + recall <= 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_n(candidate: str, reference: str, n: int = 1) -> Score:
    """Clipped n-gram overlap.

    Counts are intersected as multisets, so repeating a word that appears once
    in the reference cannot score twice.
    """
    candidate_ngrams = _ngrams(tokenize(candidate), n)
    reference_ngrams = _ngrams(tokenize(reference), n)
    if not reference_ngrams or not candidate_ngrams:
        return UNDEFINED

    overlap = sum((candidate_ngrams & reference_ngrams).values())
    precision = overlap / sum(candidate_ngrams.values())
    recall = overlap / sum(reference_ngrams.values())
    return Score(precision, recall, _f1(precision, recall))


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence, row-by-row to stay O(min) in space."""
    if len(b) > len(a):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for j, other in enumerate(b, start=1):
            if token == other:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l(candidate: str, reference: str) -> Score:
    """Longest-common-subsequence overlap.

    Rewards the same content in the same order without requiring it to be
    contiguous, which is what separates it from ROUGE-2: an answer that
    reorders a clause is penalised less than one that changes the facts.
    """
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return UNDEFINED

    lcs = _lcs_length(candidate_tokens, reference_tokens)
    precision = lcs / len(candidate_tokens)
    recall = lcs / len(reference_tokens)
    return Score(precision, recall, _f1(precision, recall))


class TokenEncoder(Protocol):
    """Maps texts to per-token vectors, special tokens already removed."""

    def __call__(self, texts: Sequence[str]) -> list[Sequence[Sequence[float]]]: ...


def local_token_encoder() -> TokenEncoder:
    """Token embeddings from the model this project already runs on.

    Imported lazily: touching sentence-transformers loads weights, and this
    module must stay importable by anything that only wants ROUGE.
    """

    def encode(texts: Sequence[str]) -> list:
        from app.services.embeddings import embedding_model

        outputs = embedding_model.encode(
            list(texts), output_value="token_embeddings", show_progress_bar=False
        )
        # [CLS] and [SEP] carry no content and would inflate every pair's
        # similarity, since both texts always have them.
        return [_to_array(tokens[1:-1]) for tokens in outputs]

    return encode


def _to_array(tokens):
    """Bring token vectors back to host memory.

    On a GPU box sentence-transformers returns CUDA tensors, which numpy
    refuses to convert. CI has no GPU, so this is a failure that only appears
    on the machine the pipeline is actually run from.
    """
    detach = getattr(tokens, "detach", None)
    return detach().cpu().numpy() if detach is not None else tokens


def _normalize(matrix):
    import numpy as np

    array = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    # A zero vector has no direction; leaving the norm at 1 maps it to zero
    # similarity against everything rather than dividing by zero.
    norms[norms == 0] = 1.0
    return array / norms


def bertscore(
    candidates: Sequence[str],
    references: Sequence[str],
    encoder: TokenEncoder | None = None,
) -> list[Score]:
    """Greedy cosine matching between contextual token embeddings.

    Recall matches every reference token to its best candidate token,
    precision does the reverse, and F1 is their harmonic mean.

    The absolute numbers are not comparable to published BERTScore figures.
    Those are computed with roberta-large and rescaled against a baseline of
    random pairs; these use the local MiniLM encoder with no rescaling, and the
    range a given encoder produces is a property of that encoder. Differences
    between two systems scored the same way are the usable signal, not the
    value on its own.
    """
    if len(candidates) != len(references):
        raise ValueError(
            f"need one reference per candidate, got {len(candidates)} and {len(references)}"
        )
    if not candidates:
        return []

    import numpy as np

    encoder = encoder or local_token_encoder()
    scorable = [
        index
        for index, (c, r) in enumerate(zip(candidates, references))
        if c.strip() and r.strip()
    ]
    scores = [UNDEFINED] * len(candidates)
    if not scorable:
        return scores

    # One batched call for both sides: encoding is the expensive part, and
    # per-pair calls would pay the model's fixed overhead twice per question.
    texts = [candidates[i] for i in scorable] + [references[i] for i in scorable]
    embedded = encoder(texts)
    half = len(scorable)

    for position, index in enumerate(scorable):
        candidate_tokens = embedded[position]
        reference_tokens = embedded[half + position]
        if len(candidate_tokens) == 0 or len(reference_tokens) == 0:
            continue

        similarity = _normalize(candidate_tokens) @ _normalize(reference_tokens).T
        precision = float(np.mean(similarity.max(axis=1)))
        recall = float(np.mean(similarity.max(axis=0)))
        scores[index] = Score(precision, recall, _f1(precision, recall))

    return scores


def score_answers(
    candidates: Sequence[str],
    references: Sequence[str],
    encoder: TokenEncoder | None = None,
    with_bertscore: bool = True,
) -> list[dict[str, float]]:
    """Every reference-based metric for each answer, keyed for `mean_metrics`.

    ROUGE is reported as F1 only. Precision and recall are available on the
    individual functions, but a table with three variants of each metric hides
    the comparison it exists to support.
    """
    if len(candidates) != len(references):
        raise ValueError(
            f"need one reference per candidate, got {len(candidates)} and {len(references)}"
        )

    semantic = (
        bertscore(candidates, references, encoder)
        if with_bertscore
        else [UNDEFINED] * len(candidates)
    )

    rows = []
    for candidate, reference, semantic_score in zip(candidates, references, semantic):
        rows.append(
            {
                "rouge1_f": rouge_n(candidate, reference, 1).f1,
                "rouge2_f": rouge_n(candidate, reference, 2).f1,
                "rougeL_f": rouge_l(candidate, reference).f1,
                "bertscore_p": semantic_score.precision,
                "bertscore_r": semantic_score.recall,
                "bertscore_f": semantic_score.f1,
            }
        )
    return rows
