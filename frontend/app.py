import concurrent.futures
import html
import json
import os
import time
import uuid

import requests
import streamlit as st

# Sibling import, not `from frontend import ...`: the image copies the contents
# of frontend/ to /app and runs `streamlit run app.py`, so there is no
# `frontend` package at runtime.
import answer_progress
import cost_poll
import oidc_login
import upload_progress

API_BASE = os.getenv("API_URL", "http://localhost:8000")
REQUEST_TIMEOUT = float(os.getenv("API_TIMEOUT", "300"))
# Passed per request, so other HTTPS calls keep the default roots.
LOCAL_CA_FILE = os.getenv("LOCAL_CA_FILE") or None
OIDC = oidc_login.OidcConfig.from_env(os.environ)

st.set_page_config(page_title="DocQ – Document Q&A", layout="wide")


# --- Login ---
@st.cache_resource
def _pending_logins() -> oidc_login.PendingLogins:
    # Shared across sessions: the provider's redirect arrives in a new one.
    return oidc_login.PendingLogins()


def _redirect(url: str, label: str) -> None:
    st.html(
        f"<script>window.location.replace({json.dumps(url)})</script>",
        unsafe_allow_javascript=True,
    )
    st.markdown(f'<a href="{html.escape(url)}" target="_self">{label}</a>', unsafe_allow_html=True)
    st.stop()


def _end_session(reason: str) -> None:
    st.session_state.pop("tokens", None)
    st.session_state.login_notice = reason
    st.rerun()


def _access_token() -> str | None:
    tokens = st.session_state.get("tokens")
    if not tokens:
        return None
    if tokens["expires_at"] - 30 < time.time():
        try:
            tokens = oidc_login.refresh(OIDC, tokens.get("refresh_token", ""))
        except oidc_login.LoginError:
            # The provider no longer knows this session, e.g. it was restarted.
            _end_session("Your session has ended. Sign in again.")
        st.session_state.tokens = tokens
    return tokens["access_token"]


def _require_login() -> None:
    if OIDC is None or st.session_state.get("tokens"):
        return
    notice = st.session_state.pop("login_notice", None)
    if notice:
        st.info(notice)
    params = st.query_params
    if "code" in params and "state" in params:
        code, state = params["code"], params["state"]
        st.query_params.clear()
        verifier = _pending_logins().take(state)
        if verifier is None:
            st.error("That sign-in link has expired or was already used. Sign in again.")
        else:
            try:
                st.session_state.tokens = oidc_login.exchange_code(OIDC, code, verifier)
            except oidc_login.LoginError as exc:
                st.error(f"Sign-in failed: {exc}")
            else:
                st.rerun()
    elif "error" in params:
        if params["error"] not in oidc_login.SILENT_LOGIN_ERRORS:
            st.error(f"Sign-in failed: {params.get('error_description', params['error'])}")
        st.query_params.clear()
    elif not notice and not st.session_state.get("signed_out"):
        # The session lives only in this page, so a refresh lands here; prompt=none
        # gets a fresh sign-in from the provider's own session without a login page.
        state, challenge = _pending_logins().start()
        _redirect(
            oidc_login.authorization_url(OIDC, state, challenge, prompt="none"),
            "Signing you in…",
        )

    state, challenge = _pending_logins().start()
    url = oidc_login.authorization_url(OIDC, state, challenge)
    st.title("📄 DocQ – Ask Your Documents")
    st.markdown(f'<a href="{html.escape(url)}" target="_self">Sign in</a>', unsafe_allow_html=True)
    st.stop()


_require_login()


# --- Session identity (carried through to Langfuse traces) ---
for key in ("session_id", "user_id"):
    if key not in st.session_state:
        st.session_state[key] = str(uuid.uuid4())

HEADERS = {
    "X-User-Id": st.session_state.user_id,
    "X-Session-Id": st.session_state.session_id,
}


def _with_auth(kwargs: dict) -> dict:
    token = _access_token() if OIDC else None
    if token:
        kwargs["headers"] = {"Authorization": f"Bearer {token}", **kwargs.get("headers", {})}
    if LOCAL_CA_FILE:
        kwargs.setdefault("verify", LOCAL_CA_FILE)
    return kwargs


def _checked(response: requests.Response) -> requests.Response:
    # A token the API rejects, e.g. signed with keys the provider has since replaced.
    if OIDC and response.status_code == 401:
        _end_session("Your session is no longer valid. Sign in again.")
    return response


def api_get(path: str, **kwargs):
    return _checked(
        requests.get(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT, **_with_auth(kwargs))
    )


def api_post(path: str, **kwargs):
    return _checked(
        requests.post(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT, **_with_auth(kwargs))
    )


def api_delete(path: str, **kwargs):
    return _checked(
        requests.delete(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT, **_with_auth(kwargs))
    )


def fetch_cache_summary() -> dict:
    """Cumulative cache effect. Deliberately uncached: it changes with every
    question, and a stale hit rate is worse than none."""
    try:
        response = api_get("/query/cache")
        return response.json() if response.status_code == 200 else {}
    except requests.RequestException:
        return {}


@st.cache_data(ttl=30)
def fetch_config() -> dict:
    try:
        response = api_get("/config")
        return response.json() if response.status_code == 200 else {}
    except requests.RequestException:
        return {}


def fetch_documents() -> list[dict]:
    try:
        response = api_get("/documents")
        return response.json() if response.status_code == 200 else []
    except requests.RequestException:
        return []


def _fmt_cost(cost: dict) -> tuple[str, str]:
    """Cost as a display value and the caveat that goes under it.

    An unpriced hosted model shows "n/a", never "$0.00" — a request that was
    billed and a request that was free must not look the same.
    """
    basis = cost.get("basis", "unknown")
    usd = cost.get("usd")
    if basis == "local":
        twin = cost.get("cloud_equivalent")
        if twin:
            return f"${twin['usd']:.6f}", f"self-hosted; {twin['priced_as']} would charge this"
        return "$0.00", "self-hosted, no per-token price"
    if usd is None:
        return "n/a", "no rate configured for this model"
    # A single question against a cheap model lands well below a tenth of a
    # cent; four decimal places would round most real answers to $0.0000.
    places = 6 if 0 < usd < 0.001 else 4
    note = (
        "billed by Langfuse" if basis == "langfuse" else "estimated from token counts"
    )
    return f"${usd:.{places}f}", note


def _fmt_age(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


# Langfuse costs a trace asynchronously after ingesting it, so the figure does
# not exist when the answer arrives. Rather than make the user click for it,
# poll until it lands and give up after roughly a minute — long enough for a
# healthy ingest, short enough not to hammer a Langfuse that is switched off.
COST_POLL_INTERVAL_SECONDS = 3
COST_POLL_ATTEMPTS = 20


def _poll_billed_cost(trace_id: str) -> dict:
    """Advance one polling step for this trace, returning what is known so far.

    State is kept per trace in the session so each poll resumes rather than
    restarting the attempt count.
    """
    tracker = st.session_state.setdefault("billed_cost", {})
    entry = tracker.setdefault(trace_id, cost_poll.new_entry())
    if entry["status"] != cost_poll.WAITING:
        return entry

    try:
        response = api_get(f"/query/cost/{trace_id}")
        payload = response.json() if response.status_code == 200 else None
    except requests.RequestException:
        # A transient failure is not a verdict; it spends an attempt and
        # leaves the rest.
        payload = None

    entry = cost_poll.advance(entry, payload, COST_POLL_ATTEMPTS)
    tracker[trace_id] = entry
    return entry


@st.fragment(run_every=COST_POLL_INTERVAL_SECONDS)
def render_headline(result: dict, stats: dict, retrieval: dict, timings: dict) -> None:
    """The metric row, which upgrades its cost as soon as Langfuse has one.

    A fragment reruns itself without re-running the page, so the answer above
    is neither re-fetched nor re-rendered while this waits. Once the value
    settles the polling stops, though the fragment keeps ticking — the
    interval is fixed when the fragment is defined.
    """
    trace_id = result.get("trace_id")
    cost = stats.get("cost", {})
    cache = stats.get("cache", {})
    confidence = stats.get("confidence") or {}
    note_suffix = ""

    # Nothing was generated on a cache hit or an abstention, so there is no
    # billed cost coming. Polling for one would spend a minute of requests and
    # then report the absence as a Langfuse failure.
    # A self-hosted model is never billed; its cloud-equivalent figure is already here.
    generated = (
        cache.get("status") != "hit"
        and not confidence.get("abstained")
        and cost.get("basis") != "local"
    )

    if trace_id and generated:
        entry = _poll_billed_cost(trace_id)
        status = entry["status"]
        if status == cost_poll.RESOLVED:
            # Langfuse's figure is what the dashboards bill against, so it
            # replaces the estimate rather than sitting beside it.
            cost = {"usd": entry["usd"], "basis": "langfuse"}
        elif status == cost_poll.WAITING:
            note_suffix = (
                f" · waiting on Langfuse ({entry['attempts']}/{COST_POLL_ATTEMPTS})"
            )
        elif status == cost_poll.NOT_PRICED:
            note_suffix = " · Langfuse has no price for this model"
        elif status == cost_poll.TIMEOUT:
            note_suffix = " · Langfuse did not cost this trace in time"

    cost_value, cost_note = _fmt_cost(cost)
    cost_delta = "billed" if cost.get("basis") == "langfuse" else None

    if cache.get("status") == "hit":
        # This request generated nothing, so its own cost is zero. What is
        # worth showing is the generation it replaced.
        avoided = cache.get("usd_avoided")
        cost_value = "$0.00"
        cost_delta = "cached"
        if avoided:
            cost_note = f"reused an answer that cost ${avoided:.6f}"
        else:
            cost_note = (
                f"reused an answer worth {cache.get('tokens_avoided', 0)} tokens"
            )

    # The absolute figure when the retriever supplied one, since that is what
    # the cutoff acts on; the normalised score otherwise.
    top = confidence.get("top_relevance")
    top_help = (
        "Best absolute relevance. Comparable across queries, and the figure "
        "the confidence cutoff is applied to."
    )
    if top is None:
        top = retrieval.get("top_score")
        top_help = (
            "Best chunk score. Comparable within a response and between runs "
            "of the same retriever, not across retrievers."
        )
    mean = retrieval.get("mean_score")

    columns = st.columns(4)
    columns[0].metric(
        "Top relevance",
        f"{top:.2f}" if top is not None else "n/a",
        help=top_help,
    )
    columns[1].metric(
        "Mean relevance",
        f"{mean:.2f}" if mean is not None else "n/a",
        delta=(
            f"spread {retrieval['score_spread']:.2f}"
            if retrieval.get("score_spread") is not None
            else None
        ),
        delta_color="off",
        help="A wide spread means the lower-ranked chunks padded the prompt "
        "without contributing much.",
    )
    columns[2].metric(
        "Time",
        f"{timings.get('total', result.get('processing_time_ms', 0)):.0f} ms",
        help="End to end, including guards.",
    )
    columns[3].metric(
        "Cost",
        cost_value,
        delta=cost_delta,
        delta_color="off",
        help=cost_note + note_suffix,
    )


def fetch_estimate(payload: dict) -> dict | None:
    try:
        response = api_post("/query/estimate", json=payload, headers=HEADERS)
    except requests.RequestException:
        return None
    return response.json() if response.status_code == 200 else None


def ask_with_progress(payload: dict, estimate: dict | None) -> requests.Response:
    """POST /query in a thread while the worm crawls; auth is resolved here first."""
    kwargs = _with_auth({"json": payload, "headers": dict(HEADERS)})
    track, status = st.empty(), st.empty()
    track.html(answer_progress.track(estimate))
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            requests.post, f"{API_BASE}/query", timeout=REQUEST_TIMEOUT, **kwargs
        )
        while not future.done():
            status.caption(answer_progress.caption(time.monotonic() - start, estimate))
            time.sleep(0.25)
    track.empty()
    status.empty()
    return _checked(future.result())


def _cost_value(cost: dict) -> tuple[float | None, str]:
    twin = cost.get("cloud_equivalent_usd") or cost.get("cloud_equivalent")
    if cost.get("basis") == "local" and twin:
        return twin.get("expected", twin.get("usd")), "cloud-equivalent"
    usd = cost.get("usd")
    if isinstance(usd, dict):
        usd = usd.get("expected")
    return usd, cost.get("basis", "")


def render_estimate(est: dict) -> None:
    """What the Ask button would cost, before it is pressed."""
    path = est["path"]
    seconds = est.get("seconds") or {}
    if path == "cache_hit":
        st.info(
            f"Likely answered from the cache: about {est['measured_ms']:.0f} ms, no generation, $0."
        )
        return
    if path in ("abstain", "no_results"):
        st.info(
            "Nothing in your documents is relevant enough, so no answer would be "
            f"generated: about {est['measured_ms']:.0f} ms, $0."
        )
        return
    if path == "blocked":
        st.warning(
            "The input guard would block this question; nothing would be generated."
        )
        return

    tokens = est["tokens"]
    cost = est["cost"]
    usd, basis = _cost_value(cost)
    columns = st.columns(3)
    columns[0].metric(
        "Estimated time", f"{seconds['expected']:.1f} s" if seconds else "n/a"
    )
    columns[1].metric(
        "Estimated tokens",
        f"{tokens['input']:,} + ~{tokens['output']['expected']:.0f}",
        help="Prompt tokens, counted from the real prompt, plus expected answer tokens.",
    )
    columns[2].metric("Estimated cost", f"${usd:.6f}" if usd is not None else "n/a")
    notes = []
    if seconds:
        notes.append(f"time {seconds['low']:.1f}–{seconds['high']:.1f} s")
    notes.append(
        f"answer {tokens['output']['low']:.0f}–{tokens['output']['high']:.0f} tokens"
    )
    if basis == "cloud-equivalent":
        notes.append(f"self-hosted, so $0 billed; priced as {cost.get('priced_as')}")
    samples = est.get("history_samples", 0)
    notes.append(
        f"based on the last {samples} answers from this model"
        if samples
        else "no answers from this model yet, so time is unknown and answer length is a default"
    )
    st.caption("Likely range (8 in 10 answers): " + " · ".join(notes))


def render_estimate_check(est: dict, result: dict) -> None:
    stats = result.get("stats") or {}
    seconds = est.get("seconds")
    parts = []
    if seconds:
        parts.append(
            f"time {seconds['expected']:.1f} s → {result.get('processing_time_ms', 0) / 1000:.1f} s"
        )
    if est.get("tokens"):
        parts.append(
            f"answer tokens {est['tokens']['output']['expected']:.0f} → "
            f"{stats.get('tokens', {}).get('output', 0)}"
        )
    est_usd, _ = _cost_value(est.get("cost") or {})
    actual_usd, _ = _cost_value(stats.get("cost") or {})
    if est_usd is not None and actual_usd is not None:
        parts.append(f"cost ${est_usd:.6f} → ${actual_usd:.6f}")
    if parts:
        st.caption("Estimate → actual: " + " · ".join(parts))


def render_feedback(trace_id: str | None) -> None:
    if not trace_id:
        return
    given = st.session_state.setdefault("feedback", {})
    up, down, note = st.columns([1, 1, 8])
    for column, helpful, label in ((up, True, "👍"), (down, False, "👎")):
        if column.button(label, key=f"feedback-{helpful}-{trace_id}"):
            try:
                api_post("/query/feedback", json={"trace_id": trace_id, "helpful": helpful})
                given[trace_id] = helpful
            except requests.RequestException as exc:
                note.error(f"Feedback not sent: {exc}")
    if trace_id in given:
        note.caption("Thanks, recorded as " + ("helpful." if given[trace_id] else "not helpful."))


def render_answer(result: dict) -> None:
    """The answer, its stats and its sources."""
    stats = result.get("stats") or {}
    cache = stats.get("cache", {})

    st.markdown("### Answer")
    if cache.get("status") == "hit":
        # Stated before the answer, not tucked into the stats. A reused answer
        # to a question that only resembled yours is the failure mode of this
        # cache, and it is only catchable if the match is shown.
        matched = cache.get("matched_question") or ""
        similarity = cache.get("similarity")
        age = cache.get("age_seconds")
        detail = f"{similarity:.3f} similar" if similarity is not None else "matched"
        if age is not None:
            detail += f", answered {_fmt_age(age)} ago"
        st.info(f"Reused a cached answer to “{matched}” ({detail}).")
    st.write(result["answer"])
    render_feedback(result.get("trace_id"))

    render_stats(result)

    sources = result.get("sources", [])
    st.markdown(f"### Sources ({len(sources)})")
    if not sources:
        if (stats.get("confidence") or {}).get("abstained"):
            st.info(
                "Nothing cleared the confidence threshold, so no passages were "
                "sent to the model and no answer was generated."
            )
        else:
            st.info("No relevant passages found in your documents.")
        return
    for index, source in enumerate(sources, start=1):
        score = source["score"]
        relevance = source.get("relevance")
        label = f"{index}. {source['document_name']} — rank {score:.2f}"
        if relevance is not None:
            label += f", relevance {relevance:.3f}"
        with st.expander(label):
            st.progress(min(max(score, 0.0), 1.0))
            st.text(source["text_preview"])


def render_stats(result: dict) -> None:
    """Retrieval, timing and cost for one answer."""
    stats = result.get("stats") or {}
    if not stats:
        st.caption(f"Answered in {result.get('processing_time_ms', 0):.0f} ms")
        return

    retrieval = stats.get("retrieval", {})
    tokens = stats.get("tokens", {})
    timings = stats.get("timings_ms", {})

    render_headline(result, stats, retrieval, timings)

    with st.expander("Request detail"):
        stage_names = {
            "input_guard": "Input guard",
            "cache_lookup": "Cache lookup",
            "retrieval": "Retrieval",
            "confidence": "Confidence cutoff",
            "context_guard": "Context guard",
            "generation": "Generation",
            "output_guard": "Output guard",
            "total": "Total",
        }
        st.markdown("**Where the time went**")
        st.dataframe(
            [
                {"Stage": stage_names.get(k, k), "ms": round(v, 1)}
                for k, v in timings.items()
            ],
            width="stretch",
            hide_index=True,
        )

        left, right = st.columns(2)
        with left:
            st.markdown("**Retrieval**")
            st.write(
                {
                    "chunks": retrieval.get("chunks"),
                    "documents": retrieval.get("documents"),
                    "retriever": retrieval.get("retriever"),
                    "reranker": retrieval.get("reranker"),
                    "top / mean / min": " / ".join(
                        f"{retrieval[key]:.3f}" if retrieval.get(key) is not None else "n/a"
                        for key in ("top_score", "mean_score", "min_score")
                    ),
                }
            )
        with right:
            model = stats.get("model", {})
            st.markdown("**Model and tokens**")
            st.write(
                {
                    "provider": model.get("provider"),
                    "model": model.get("name"),
                    "input tokens": tokens.get("input"),
                    "output tokens": tokens.get("output"),
                    "cost basis": stats.get("cost", {}).get("basis"),
                }
            )

        confidence = stats.get("confidence")
        if confidence:
            st.markdown("**Confidence cutoff**")
            if not confidence.get("enabled"):
                st.caption(
                    "Reporting only — no threshold is configured, so nothing "
                    "was dropped."
                )
            st.write(
                {
                    "considered": confidence.get("considered"),
                    "kept": confidence.get("kept"),
                    "dropped (below floor)": confidence.get("dropped_below_floor"),
                    "dropped (below top)": confidence.get("dropped_below_relative"),
                    "no absolute score": confidence.get("unscored"),
                    "top relevance": confidence.get("top_relevance"),
                }
            )

        trace_id = result.get("trace_id")
        if trace_id:
            st.caption(f"Langfuse trace `{trace_id}`")

    guards = stats.get("guards", {})
    flagged = [v for key in ("input", "context", "output") for v in guards.get(key, [])]
    if flagged:
        st.warning("Guardrails acted on this request:\n\n" + "\n".join(f"- {v}" for v in flagged))


st.title("📄 DocQ – Ask Your Documents")

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    if OIDC is not None and st.session_state.get("tokens"):
        who = oidc_login.unverified_claims(st.session_state.tokens.get("id_token", ""))
        st.caption(f"Signed in as {who.get('email') or who.get('preferred_username') or 'unknown'}")
        if st.button("Sign out"):
            tokens = st.session_state.pop("tokens")
            url = oidc_login.logout_url(OIDC, tokens.get("id_token"))
            if url:
                _redirect(url, "Signing you out…")
            # Without an end-session URL the provider's session stays open, so only
            # this page is signed out: a refresh signs back in.
            st.session_state.signed_out = True
            st.rerun()

    st.header("Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        # Guard against re-uploading the same file on every Streamlit rerun.
        signature = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload") != signature:
            st.session_state.last_upload = signature
            files = {
                "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")
            }
            try:
                with st.spinner("Uploading..."):
                    response = api_post("/documents/upload", files=files, headers=HEADERS)

                if response.status_code == 202:
                    doc_id = response.json()["id"]
                    progress = st.empty()
                    started = time.monotonic()
                    while True:
                        status = api_get(f"/documents/{doc_id}/status").json()
                        state = status.get("status")
                        if state == "ready":
                            progress.success("Processing complete")
                            break
                        if state == "error":
                            progress.error(
                                status.get("error_message", "Processing failed")
                            )
                            break
                        if state not in ("uploaded", "processing"):
                            progress.error(f"Unexpected status: {state}")
                            break
                        percent, text = upload_progress.describe(
                            status, time.monotonic() - started
                        )
                        progress.progress(percent, text=text)
                        time.sleep(1)
                elif response.status_code == 409:
                    st.info("This document has already been uploaded.")
                else:
                    st.error(f"Upload failed: {response.text}")
            except requests.RequestException as exc:
                st.error(f"Cannot reach the API: {exc}")

    st.divider()

    # Retrieval stack is configured per process, so surface it rather than
    # letting the UI imply the answer came from something else.
    st.header("Active configuration")
    config = fetch_config()
    if config:
        reranker = config.get("reranker_model") or "off"
        st.markdown(
            f"""
            - **Retriever:** `{config.get("retriever") or "unset"}`
            - **Reranker:** `{reranker}`
            - **LLM:** `{config.get("llm_provider")}` / `{config.get("llm_model")}`
            - **Prompts:** `{config.get("prompt_source")}`
            """
        )
        st.caption(
            "Set via environment variables. Compare retrieval strategies with "
            "`python -m evals.cli run`."
        )
    else:
        st.warning("Could not read configuration from the API.")

    st.divider()

    st.header("Semantic cache")
    summary = fetch_cache_summary()
    if not summary.get("enabled", False):
        st.caption(
            "Off. Set `SEMANTIC_CACHE_ENABLED=true` to reuse answers to "
            "questions that mean the same thing."
        )
    else:
        lookups = summary.get("lookups", 0)
        hit_rate = summary.get("hit_rate")
        left, right = st.columns(2)
        left.metric(
            "Hit rate",
            f"{hit_rate:.0%}" if hit_rate is not None else "n/a",
            help=f"{summary.get('hits', 0)} of {lookups} lookups.",
        )
        right.metric(
            "Saved",
            f"${summary.get('usd_avoided', 0.0):.4f}",
            help="Only counts hits whose original generation had a known "
            "price. Hits on a self-hosted model save tokens and latency but "
            "no money.",
        )
        unpriced = summary.get("unpriced_hits", 0)
        st.caption(
            f"{summary.get('tokens_avoided', 0):,} tokens avoided"
            + (f" · {unpriced} unpriced hits" if unpriced else "")
            + f" · matches above {summary.get('threshold', 0):.2f} cosine"
        )
        if st.button("Clear cached answers"):
            try:
                response = api_delete("/query/cache")
                if response.status_code == 200:
                    st.success(f"Removed {response.json().get('removed', 0)} answers.")
                    st.rerun()
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Cannot reach the API: {exc}")

    st.divider()

    st.header("🛠️ Prompt admin")
    with st.expander("Manage prompts"):
        if st.button("Flush prompt cache"):
            try:
                response = api_post("/prompts/cache/flush")
                if response.status_code == 200:
                    st.success("Prompt cache cleared.")
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Cannot reach the API: {exc}")

        st.markdown("**Upload a YAML prompt**")
        yaml_file = st.file_uploader(
            "Choose a .yaml file", type=["yaml", "yml"], key="prompt_yaml_upload"
        )
        if yaml_file is not None and st.button("Create from file", key="create_file"):
            files = {
                "prompt_file": (yaml_file.name, yaml_file.getvalue(), "application/x-yaml")
            }
            try:
                response = api_post("/prompts/prompt", files=files)
                if response.status_code == 201:
                    st.success(response.json().get("message", "Prompt created"))
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Cannot reach the API: {exc}")

        st.markdown("**Or paste YAML**")
        yaml_text = st.text_area("YAML content", height=200, key="yaml_text")
        if st.button("Create from text", key="create_text"):
            if not yaml_text.strip():
                st.warning("Paste some YAML first.")
            else:
                files = {
                    "prompt_file": (
                        "prompt.yaml",
                        yaml_text.encode("utf-8"),
                        "application/x-yaml",
                    )
                }
                try:
                    response = api_post("/prompts/prompt", files=files)
                    if response.status_code == 201:
                        st.success(response.json().get("message", "Prompt created"))
                    else:
                        st.error(response.text)
                except requests.RequestException as exc:
                    st.error(f"Cannot reach the API: {exc}")


# ------------------------------------------------------------------- main ---
documents = fetch_documents()
ready_documents = [d for d in documents if d["status"] == "ready"]

tab_ask, tab_library = st.tabs(["Ask", f"Library ({len(documents)})"])

with tab_ask:
    if not ready_documents:
        st.info("Upload a PDF to get started. Answers are drawn only from your documents.")

    # A form keeps the query from re-firing every time a widget changes; without
    # it, moving the slider re-runs the whole question.
    with st.form("ask"):
        question = st.text_input(
            "Ask a question about your documents",
            placeholder="e.g. What were the main findings?",
        )

        col_k, col_scope = st.columns([1, 2])
        with col_k:
            top_k = st.slider(
                "Sources to retrieve",
                min_value=1,
                max_value=10,
                value=3,
                help="More sources can improve coverage but slow generation.",
            )
        with col_scope:
            selected = st.multiselect(
                "Limit to specific documents (optional)",
                options=[d["id"] for d in ready_documents],
                format_func=lambda doc_id: next(
                    (d["filename"] for d in ready_documents if d["id"] == doc_id), doc_id
                ),
                help="Leave empty to search everything.",
            )

        col_ask, col_estimate, _ = st.columns([1, 3, 4])
        submitted = col_ask.form_submit_button("Ask", type="primary")
        estimated = col_estimate.form_submit_button("Estimate time and cost")

    request_key = (question.strip(), top_k, tuple(selected))
    payload = {"question": question, "top_k": top_k}
    if selected:
        payload["document_ids"] = selected

    if (submitted or estimated) and not question.strip():
        st.warning("Enter a question first.")
    elif estimated:
        try:
            with st.spinner("Estimating..."):
                response = api_post("/query/estimate", json=payload, headers=HEADERS)
            if response.status_code == 200:
                st.session_state.estimate = {
                    "key": request_key,
                    "result": response.json(),
                }
                st.session_state.estimate_fresh = True
            else:
                st.error(f"Estimate failed: {response.text}")
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_BASE}: {exc}")
    elif submitted:
        estimate = st.session_state.get("estimate")
        # An estimate shown before an earlier answer may no longer hold, e.g. now a cache hit.
        if not (
            estimate
            and estimate["key"] == request_key
            and st.session_state.get("estimate_fresh")
        ):
            result = fetch_estimate(payload)
            estimate = {"key": request_key, "result": result} if result else None
            st.session_state.estimate = estimate
        st.session_state.estimate_fresh = False
        st.session_state.answer_estimate = estimate["result"] if estimate else None

        try:
            response = ask_with_progress(
                payload, estimate["result"] if estimate else None
            )

            if response.status_code == 200:
                # Held in session state rather than rendered straight from the
                # response: the cost poller triggers reruns, and an answer that
                # only exists inside the submit branch would vanish on the
                # first one.
                st.session_state.last_answer = response.json()
            else:
                st.session_state.pop("last_answer", None)
                st.error(f"Query failed: {response.text}")
        except requests.RequestException as exc:
            st.session_state.pop("last_answer", None)
            st.error(f"Could not reach the API at {API_BASE}: {exc}")

    estimate = st.session_state.get("estimate")
    answer = st.session_state.get("last_answer")
    if (
        estimate
        and estimate["key"] == request_key
        and st.session_state.get("estimate_fresh")
    ):
        render_estimate(estimate["result"])
    if answer:
        if st.session_state.get("answer_estimate"):
            render_estimate_check(st.session_state.answer_estimate, answer)
        render_answer(answer)

with tab_library:
    if not documents:
        st.info("No documents uploaded yet.")
    else:
        badges = {"ready": "✅", "processing": "⏳", "uploaded": "⏳", "error": "❌"}
        st.dataframe(
            [
                {
                    "": badges.get(doc["status"], "•"),
                    "Document": doc["filename"],
                    "Status": doc["status"],
                    "Uploaded": (doc["created_at"] or "")[:19].replace("T", " "),
                    "Error": doc["error_message"] or "",
                }
                for doc in documents
            ],
            width="stretch",
            hide_index=True,
        )
