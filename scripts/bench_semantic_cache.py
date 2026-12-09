"""Benchmark the semantic cache against plain RAG; run inside the api container."""

import argparse
import asyncio
import json
import statistics
import time
import uuid
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "cache_bench.json"


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "median_ms": round(statistics.median(ordered), 1),
        "p95_ms": round(ordered[max(0, int(len(ordered) * 0.95) - 1)], 1),
        "mean_ms": round(statistics.fmean(ordered), 1),
    }


async def timed(coro) -> tuple[float, object]:
    start = time.perf_counter()
    result = await coro
    return (time.perf_counter() - start) * 1000, result


async def main(threshold: float, out: str | None) -> dict:
    from app.config import settings
    from app.dependencies import (
        cache_index_name,
        get_llm_provider,
        get_prompt_manager,
        get_retriever,
        semantic_cache_url,
    )
    from app.services.cache.semantic import SemanticCache, fingerprint
    from app.services.cache.store import ValkeySearchCacheStore
    from app.services.corpus import current_version
    from app.services.embeddings import (
        EMBEDDING_MODEL_NAME,
        embed_texts,
        embedding_dimension,
    )
    from app.services.guardrails import (
        build_context_guard,
        build_input_guard,
        build_output_guard,
    )
    from app.services.qa.qa_service import QAService

    data = json.loads(DATASET.read_text(encoding="utf-8"))
    bases = [a for a, _ in data["pairs"]]
    paraphrases = [b for _, b in data["pairs"]]
    controls = data["controls"]

    dim = embedding_dimension()
    index = cache_index_name(f"bench_{uuid.uuid4().hex[:6]}", EMBEDDING_MODEL_NAME, dim)
    store = ValkeySearchCacheStore(url=semantic_cache_url(), index_name=index, dim=dim)
    cache = SemanticCache(
        store=store,
        embed=lambda t: embed_texts([t])[0],
        threshold=threshold,
        ttl_seconds=3600,
        max_entries=0,
        embedding_model=EMBEDDING_MODEL_NAME,
        corpus_version=current_version,
    )

    def build(with_cache: bool) -> QAService:
        guards = settings.guardrails_enabled
        return QAService(
            retriever=get_retriever(),
            prompt_manager=get_prompt_manager(),
            llm_provider=get_llm_provider(),
            input_guard=build_input_guard(settings.max_query_chars) if guards else None,
            output_guard=build_output_guard() if guards else None,
            context_guard=build_context_guard() if guards else None,
            provider_name=settings.llm_provider,
            cache=cache if with_cache else None,
        )

    plain, cached = build(False), build(True)
    client = store._connect()

    # Warm up so the first sample is not a cold start.
    await plain.answer_question("warm up")
    await store.ensure_index()
    memory_before = (await client.info("memory"))["used_memory"]

    embed_ms = [(await timed(cache.embed_query(q)))[0] for q in bases + paraphrases]
    vectors = [await cache.embed_query(q) for q in bases]

    no_cache = [(await timed(plain.answer_question(q)))[0] for q in bases]

    misses, statuses = [], []
    memory_after_first = None
    for q in bases:
        ms, result = await timed(cached.answer_question(q))
        misses.append(ms)
        statuses.append(result["stats"]["cache"]["status"])
        if memory_after_first is None:
            # The first write allocates the index's vector storage.
            memory_after_first = (await client.info("memory"))["used_memory"]

    hits, paraphrase_results = [], []
    for q in paraphrases:
        ms, result = await timed(cached.answer_question(q))
        cache_stats = result["stats"]["cache"]
        paraphrase_results.append(
            {"question": q, "status": cache_stats["status"], "similarity": cache_stats.get("similarity")}
        )
        (hits if cache_stats["status"] == "hit" else misses).append(ms)

    # Same namespace as above; searched only, so controls add no entries.
    prompt_fp = fingerprint(cached._get_template().template)
    control_results = []
    for q in controls:
        prepared = await cache.prepare(q, plain.llm_provider.model_name, prompt_fp, 5, None)
        lookup = await cache.search(prepared.namespace, q, prepared.vector)
        control_results.append({"question": q, "status": lookup.status, "similarity": lookup.similarity})

    search_ms = []
    for v in vectors:
        start = time.perf_counter()
        await store.nearest("bench-probe", v, 3)
        search_ms.append((time.perf_counter() - start) * 1000)

    memory_after = (await client.info("memory"))["used_memory"]
    index_info = await client.ft(index).info()
    entries = int(index_info.get("num_docs", 0))

    hit_count = sum(1 for r in paraphrase_results if r["status"] == "hit")
    report = {
        "llm": f"{settings.llm_provider}/{plain.llm_provider.model_name}",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "threshold": threshold,
        "questions": {"base": len(bases), "paraphrases": len(paraphrases), "controls": len(controls)},
        "embedding": summary(embed_ms),
        "vector_search": summary(search_ms),
        "rag_without_cache": summary(no_cache),
        "cache_miss_end_to_end": summary(misses),
        "cache_hit_end_to_end": summary(hits) if hits else None,
        "first_pass_statuses": statuses,
        "paraphrase_hit_rate": round(hit_count / len(paraphrases), 3),
        "paraphrases": paraphrase_results,
        "controls_wrongly_hit": sum(1 for r in control_results if r["status"] == "hit"),
        "controls": control_results,
        "cache_entries": entries,
        "valkey_memory_first_entry_bytes": memory_after_first - memory_before,
        "valkey_memory_per_further_entry_bytes": (
            round((memory_after - memory_after_first) / (entries - 1)) if entries > 1 else None
        ),
    }

    async for key in client.scan_iter(match=f"docq:sc:{index}:*"):
        await client.delete(key)
    await client.execute_command("FT.DROPINDEX", index)

    text = json.dumps(report, indent=2)
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--out")
    args = parser.parse_args()
    asyncio.run(main(args.threshold, args.out))
