import os
import time
import uuid

import requests
import streamlit as st

API_BASE = os.getenv("API_URL", "http://localhost:8000")
REQUEST_TIMEOUT = float(os.getenv("API_TIMEOUT", "300"))

st.set_page_config(page_title="DocQ – Document Q&A", layout="wide")


# --- Session identity (carried through to Langfuse traces) ---
for key in ("session_id", "user_id"):
    if key not in st.session_state:
        st.session_state[key] = str(uuid.uuid4())

HEADERS = {
    "X-User-Id": st.session_state.user_id,
    "X-Session-Id": st.session_state.session_id,
}


def api_get(path: str, **kwargs):
    return requests.get(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT, **kwargs)


def api_post(path: str, **kwargs):
    return requests.post(f"{API_BASE}{path}", timeout=REQUEST_TIMEOUT, **kwargs)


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


st.title("📄 DocQ – Ask Your Documents")

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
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
                    with st.spinner("Processing document..."):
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
                            progress.info(f"Status: {state}")
                            time.sleep(2)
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

        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and not question.strip():
        st.warning("Enter a question first.")
    elif submitted:
        payload = {"question": question, "top_k": top_k}
        if selected:
            payload["document_ids"] = selected

        try:
            with st.spinner("Searching your documents..."):
                response = api_post("/query", json=payload, headers=HEADERS)

            if response.status_code == 200:
                result = response.json()

                st.markdown("### Answer")
                st.write(result["answer"])

                sources = result.get("sources", [])
                st.markdown(f"### Sources ({len(sources)})")
                if sources:
                    for index, source in enumerate(sources, start=1):
                        score = source["score"]
                        with st.expander(
                            f"{index}. {source['document_name']} — relevance {score:.2f}"
                        ):
                            st.progress(min(max(score, 0.0), 1.0))
                            st.text(source["text_preview"])
                else:
                    st.info("No relevant passages found in your documents.")

                st.caption(f"Answered in {result['processing_time_ms']:.0f} ms")
            else:
                st.error(f"Query failed: {response.text}")
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_BASE}: {exc}")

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
