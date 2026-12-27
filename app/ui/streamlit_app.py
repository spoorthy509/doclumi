"""
doclumi — AI Research and Knowledge Assistant (Streamlit UI).

Run locally with:
    streamlit run app/ui/streamlit_app.py

Features:
- Minimal purple & white aesthetic with Dark / Light mode toggle
- Sidebar for multi-document uploads, URL ingestion, RAG settings & chat history
- Central conversational RAG interface with citation cards & verification badges
- Dedicated tabs for Summarize & Compare, Research Report, Documents & Evaluation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

# Ensure project root is importable when invoked via `streamlit run app/ui/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.config import get_settings
from app.rag.llm import LLMConfigurationError
from app.rag.pipeline import DocLumiPipeline
from app.schemas import EvalSample, QueryRequest, RetrievalMode
from app.ui.api_client import DocLumiClient
from app.ui.theme import (
    get_theme_css,
    render_brand_html,
    render_citation_card_html,
    render_verification_badge_html,
)

st.set_page_config(
    page_title="doclumi — AI Research Assistant",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _get_direct_pipeline() -> DocLumiPipeline:
    return DocLumiPipeline(settings=get_settings())


def get_client() -> DocLumiClient:
    settings = get_settings()
    if settings.use_api_backend:
        return DocLumiClient(settings=settings)
    return DocLumiClient(settings=settings, direct_pipeline=_get_direct_pipeline())


def _init_session_state(client: DocLumiClient) -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "active_session_id" not in st.session_state:
        sessions = client.list_sessions()
        if sessions:
            st.session_state.active_session_id = sessions[0].session_id
        else:
            st.session_state.active_session_id = client.create_session().session_id
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_summary" not in st.session_state:
        st.session_state.last_summary = None
    if "last_comparison" not in st.session_state:
        st.session_state.last_comparison = None
    if "last_report" not in st.session_state:
        st.session_state.last_report = None
    if "last_eval_results" not in st.session_state:
        st.session_state.last_eval_results = None


def _render_sidebar(client: DocLumiClient, documents):
    with st.sidebar:
        st.markdown(render_brand_html("Advanced RAG Research"), unsafe_allow_html=True)

        # Theme Toggle
        dark_toggle = st.toggle(
            "Dark mode",
            value=st.session_state.dark_mode,
            key="dark_mode_toggle",
        )
        if dark_toggle != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_toggle
            st.rerun()

        st.divider()

        # --- Add Knowledge Sources ---
        st.markdown("#### Upload Sources")
        uploaded_files = st.file_uploader(
            "PDF, TXT, or Markdown files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files and st.button("Process & Index Files", type="primary", use_container_width=True):
            with st.spinner("Extracting, chunking, and embedding documents..."):
                ok_count = 0
                for f in uploaded_files:
                    result = client.ingest_file(f.getvalue(), f.name)
                    if result.success:
                        ok_count += 1
                        if result.duplicate:
                            st.info(result.message)
                        else:
                            st.success(result.message)
                    else:
                        st.error(result.message)
                if ok_count:
                    st.rerun()

        url_input = st.text_input(
            "Add Website or PDF URL",
            placeholder="https://arxiv.org/abs/...",
            key="sidebar_url_input",
        )
        if st.button("Index URL", use_container_width=True, disabled=not url_input.strip()):
            with st.spinner("Fetching and indexing URL content..."):
                res = client.ingest_url(url_input.strip())
                if res.success:
                    st.info(res.message) if res.duplicate else st.success(res.message)
                    st.rerun()
                else:
                    st.error(res.message)

        st.divider()

        # --- RAG Controls ---
        with st.expander("Retrieval Settings", expanded=False):
            mode_options = {
                "Hybrid + Rerank (Best)": RetrievalMode.HYBRID_RERANK,
                "Hybrid (Dense + BM25)": RetrievalMode.HYBRID,
                "Semantic Vector Only": RetrievalMode.SEMANTIC,
                "BM25 Keyword Only": RetrievalMode.BM25,
            }
            mode_label = st.selectbox(
                "Retrieval Strategy",
                options=list(mode_options.keys()),
                index=0,
            )
            retrieval_mode = mode_options[mode_label]
            top_k = st.slider("Chunks to Retrieve (Top-K)", min_value=2, max_value=12, value=5)
            use_memory = st.checkbox("Conversational Memory", value=True)
            verify_answer = st.checkbox("Verify Context (Anti-Hallucination)", value=True)

            doc_filter_ids: Optional[List[str]] = None
            if documents:
                doc_map = {f"{d.source_name} ({d.chunk_count}c)": d.doc_id for d in documents}
                selected = st.multiselect(
                    "Scope to Specific Docs (optional)",
                    options=list(doc_map.keys()),
                )
                if selected:
                    doc_filter_ids = [doc_map[label] for label in selected]

        st.divider()

        # --- Chat History Manager ---
        col_h1, col_h2 = st.columns([0.65, 0.35])
        with col_h1:
            st.markdown("#### Chat History")
        with col_h2:
            if st.button("+ New", use_container_width=True, key="new_chat_btn"):
                new_sess = client.create_session()
                st.session_state.active_session_id = new_sess.session_id
                st.rerun()

        sessions = client.list_sessions()
        if not sessions:
            st.caption("No conversations yet.")
        else:
            for sess in sessions[:15]:
                is_active = sess.session_id == st.session_state.active_session_id
                c1, c2 = st.columns([0.82, 0.18])
                with c1:
                    label = sess.title if len(sess.title) <= 28 else sess.title[:26] + "…"
                    btn_type = "primary" if is_active else "secondary"
                    if st.button(
                        label,
                        key=f"sess_{sess.session_id}",
                        use_container_width=True,
                        type=btn_type,
                    ):
                        st.session_state.active_session_id = sess.session_id
                        st.rerun()
                with c2:
                    if st.button("×", key=f"del_sess_{sess.session_id}", help="Delete chat"):
                        client.delete_session(sess.session_id)
                        if is_active:
                            remaining = client.list_sessions()
                            st.session_state.active_session_id = (
                                remaining[0].session_id
                                if remaining
                                else client.create_session().session_id
                            )
                        st.rerun()

        return retrieval_mode, top_k, use_memory, verify_answer, doc_filter_ids


def _render_status_banner(client: DocLumiClient, documents) -> None:
    try:
        health = client.health()
    except Exception as exc:
        st.error(f"Backend connection error: {exc}")
        return

    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
    with c1:
        st.markdown(
            f"<h2 style='margin:0; letter-spacing:-0.02em;'>Research Workspace</h2>"
            f"<div style='font-size:0.82rem; color:var(--dl-muted);'>"
            f"LLM: <b>{health.gemini_model}</b> · "
            f"Embeddings: <b>{health.embedding_model}</b> · "
            f"{'API Ready' if health.gemini_configured else 'API Key Missing'}</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.metric("Documents", len(documents))
    with c3:
        st.metric("Indexed Chunks", sum(d.chunk_count for d in documents))
    with c4:
        mode_tag = "FastAPI" if get_settings().use_api_backend else "Local Core"
        st.metric("Backend", mode_tag)

    if not health.gemini_configured:
        st.warning(
            "**Gemini API key not configured yet.** Copy `.env.example` to `.env` and add "
            "`GEMINI_API_KEY` to enable AI answers, summaries, comparisons, and reports. "
            "Document uploads, embeddings, and retrieval evaluation already work locally!"
        )


def _render_chat_tab(
    client: DocLumiClient,
    documents,
    retrieval_mode: RetrievalMode,
    top_k: int,
    use_memory: bool,
    verify_answer: bool,
    doc_filter_ids: Optional[List[str]],
) -> None:
    session_id = st.session_state.active_session_id
    messages = client.get_session_messages(session_id)

    if not messages:
        st.markdown(
            """
            <div class="dl-hero">
                <h2>Ask anything across your research library</h2>
                <p>
                    Upload PDFs, papers, notes, or website URLs in the sidebar.
                    doclumi combines <b>dense embeddings</b>, <b>BM25 keyword search</b>,
                    <b>cross-encoder reranking</b>, and <b>context verification</b>
                    to deliver grounded answers with clickable source citations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        starters = [
            "Summarize the core findings across my uploaded documents.",
            "Compare the methodologies and key trade-offs discussed.",
            "What limitations or open research questions are mentioned?",
        ]
        cols = st.columns(len(starters))
        for col, text in zip(cols, starters):
            with col:
                if st.button(text, use_container_width=True, key=f"starter_{hash(text)}"):
                    st.session_state.pending_prompt = text
                    st.rerun()

    # Render message history
    for msg in messages:
        avatar = "🟣" if msg.role == "assistant" else "👤"
        with st.chat_message(msg.role, avatar=avatar):
            st.markdown(msg.content)
            if msg.role == "assistant":
                if msg.verification:
                    st.markdown(
                        render_verification_badge_html(msg.verification),
                        unsafe_allow_html=True,
                    )
                if msg.metadata and msg.metadata.get("standalone_question"):
                    orig_meta = msg.metadata.get("retrieval_mode", "")
                    lat = msg.metadata.get("latency_ms")
                    caption_parts = []
                    if orig_meta:
                        caption_parts.append(f"Retrieval: `{orig_meta}`")
                    if lat:
                        caption_parts.append(f"Latency: `{lat:.0f} ms`")
                    if caption_parts:
                        st.caption(" · ".join(caption_parts))

                if msg.citations:
                    with st.expander(f"View {len(msg.citations)} Source Citation(s)", expanded=False):
                        for cite in msg.citations:
                            st.markdown(render_citation_card_html(cite), unsafe_allow_html=True)

    # Chat input
    prompt_from_input = st.chat_input("Ask a question about your documents...")
    user_prompt = prompt_from_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if user_prompt:
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="🟣"):
            with st.spinner("Searching documents, reranking evidence, and verifying context..."):
                try:
                    response = client.ask(
                        QueryRequest(
                            question=user_prompt,
                            session_id=session_id,
                            top_k=top_k,
                            retrieval_mode=retrieval_mode,
                            doc_ids=doc_filter_ids,
                            verify_answer=verify_answer,
                            use_memory=use_memory,
                        )
                    )
                except (LLMConfigurationError, RuntimeError) as exc:
                    st.error(str(exc))
                    return
                except Exception as exc:
                    st.error(f"Unexpected error while answering: {exc}")
                    return

            st.markdown(response.answer)
            st.markdown(
                render_verification_badge_html(response.verification),
                unsafe_allow_html=True,
            )
            st.caption(
                f"Retrieval: `{response.retrieval_mode.value}` · Latency: `{response.latency_ms:.0f} ms`"
            )
            if response.citations:
                with st.expander(f"View {len(response.citations)} Source Citation(s)", expanded=True):
                    for cite in response.citations:
                        st.markdown(render_citation_card_html(cite), unsafe_allow_html=True)

        st.rerun()


def _render_research_studio_tab(client: DocLumiClient, documents) -> None:
    if not documents:
        st.info("Upload at least one document in the sidebar to summarize or compare sources.")
        return

    doc_map = {d.source_name: d.doc_id for d in documents}
    col_sum, col_cmp = st.columns(2)

    with col_sum:
        st.markdown("### Document Summarizer")
        sum_selected = st.multiselect(
            "Select document(s) to summarize",
            options=list(doc_map.keys()),
            default=[list(doc_map.keys())[0]],
            key="sum_docs",
        )
        sum_style = st.selectbox(
            "Summary format",
            options=["structured", "brief", "executive"],
            index=0,
        )
        if st.button("Generate Summary", type="primary", use_container_width=True, disabled=not sum_selected):
            with st.spinner("Synthesizing summary from representative chunks..."):
                try:
                    ids = [doc_map[name] for name in sum_selected]
                    st.session_state.last_summary = client.summarize(ids, style=sum_style)
                except Exception as exc:
                    st.error(str(exc))

        if st.session_state.last_summary:
            out = st.session_state.last_summary
            with st.container(border=True):
                st.markdown(f"#### {out.title}")
                st.markdown(out.content)
                st.download_button(
                    "Download Summary (.md)",
                    data=out.content,
                    file_name="doclumi_summary.md",
                    mime="text/markdown",
                )

    with col_cmp:
        st.markdown("### Side-by-Side Comparison")
        cmp_selected = st.multiselect(
            "Select 2+ documents to compare",
            options=list(doc_map.keys()),
            default=list(doc_map.keys())[:2] if len(doc_map) >= 2 else [],
            key="cmp_docs",
        )
        focus = st.text_input(
            "Comparison focus",
            value="key themes, methodology, findings, and contradictions",
        )
        can_compare = len(cmp_selected) >= 2
        if st.button("Compare Documents", type="primary", use_container_width=True, disabled=not can_compare):
            with st.spinner("Analyzing similarities, differences, and trade-offs..."):
                try:
                    ids = [doc_map[name] for name in cmp_selected]
                    st.session_state.last_comparison = client.compare(ids, focus=focus)
                except Exception as exc:
                    st.error(str(exc))
        if not can_compare:
            st.caption("Upload/select at least 2 documents to run comparison.")

        if st.session_state.last_comparison:
            out = st.session_state.last_comparison
            with st.container(border=True):
                st.markdown(f"#### {out.title}")
                st.markdown(out.content)
                st.download_button(
                    "Download Comparison (.md)",
                    data=out.content,
                    file_name="doclumi_comparison.md",
                    mime="text/markdown",
                )


def _render_report_tab(client: DocLumiClient, documents) -> None:
    st.markdown("### Automatic Research Report Generator")
    st.caption(
        "Retrieves top cross-document evidence using Hybrid Search + Reranking and "
        "compiles a structured Markdown research report with citations."
    )

    if not documents:
        st.info("Upload research papers, PDFs, or URLs to generate reports.")
        return

    doc_map = {d.source_name: d.doc_id for d in documents}
    topic = st.text_input(
        "Research Report Topic",
        placeholder="e.g., Retrieval-Augmented Generation architectures and evaluation methods",
    )
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        selected = st.multiselect("Limit to specific sources (optional)", options=list(doc_map.keys()))
    with c2:
        top_k = st.slider("Evidence Chunks", min_value=5, max_value=20, value=10)
    with c3:
        include_cites = st.checkbox("Inline Citations", value=True)

    if st.button("Generate Research Report", type="primary", disabled=len(topic.strip()) < 3):
        with st.spinner("Gathering evidence and drafting your structured research report..."):
            try:
                ids = [doc_map[n] for n in selected] if selected else None
                st.session_state.last_report = client.generate_report(
                    topic=topic.strip(),
                    doc_ids=ids,
                    top_k=top_k,
                    include_citations=include_cites,
                )
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.last_report:
        report = st.session_state.last_report
        st.divider()
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in report.title[:40])
        st.download_button(
            "Download Research Report (.md)",
            data=report.content,
            file_name=f"doclumi_report_{safe_name}.md",
            mime="text/markdown",
        )
        with st.container(border=True):
            st.markdown(report.content)
        if report.citations:
            with st.expander(f"Evidence Used ({len(report.citations)} chunks)"):
                for cite in report.citations:
                    st.markdown(render_citation_card_html(cite), unsafe_allow_html=True)


def _render_documents_tab(client: DocLumiClient, documents) -> None:
    st.markdown("### Document Library")
    if not documents:
        st.info("No documents indexed yet. Upload files or add a URL in the sidebar.")
        return

    search = st.text_input("Filter documents by name", placeholder="Search library...")
    filtered = [
        d for d in documents if not search.strip() or search.lower() in d.source_name.lower()
    ]

    for doc in filtered:
        with st.container(border=True):
            c1, c2 = st.columns([0.84, 0.16])
            with c1:
                st.markdown(
                    f"<div class='dl-doc-title'>{doc.source_name}</div>"
                    f"<div class='dl-doc-sub'>"
                    f"<span class='dl-score-chip'>{doc.source_type.value.upper()}</span> &nbsp;"
                    f"{doc.page_count} page(s) · {doc.chunk_count} chunks · "
                    f"{doc.char_count:,} chars · ID: <code>{doc.doc_id}</code>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if doc.origin and doc.origin.startswith("http"):
                    st.caption(f"URL: {doc.origin}")
                if doc.summary:
                    with st.expander("Cached Summary"):
                        st.markdown(doc.summary)
            with c2:
                if st.button("Delete", key=f"del_doc_{doc.doc_id}", use_container_width=True):
                    if client.delete_document(doc.doc_id):
                        st.success(f"Removed '{doc.source_name}'.")
                        st.rerun()
                    else:
                        st.error("Failed to delete document.")


def _render_evaluation_tab(client: DocLumiClient, documents) -> None:
    st.markdown("### Retrieval Evaluation Lab")
    st.caption(
        "Quantitatively compare **Semantic Search**, **BM25**, **Hybrid (RRF)**, and "
        "**Hybrid + Cross-Encoder Reranking** using Hit Rate@K, MRR, Precision@K, and Recall@K."
    )

    sample_path = PROJECT_ROOT / "eval_datasets" / "sample_eval.json"
    default_json = (
        sample_path.read_text(encoding="utf-8")
        if sample_path.exists()
        else json.dumps(
            [
                {
                    "question": "What are the main findings of the paper?",
                    "relevant_sources": [documents[0].source_name] if documents else ["paper"],
                }
            ],
            indent=2,
        )
    )

    raw_dataset = st.text_area(
        "Evaluation Dataset (JSON list of `{question, relevant_sources}`)",
        value=default_json,
        height=210,
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        eval_k = st.slider("Top-K", min_value=1, max_value=10, value=5, key="eval_k")
    with c2:
        selected_modes = st.multiselect(
            "Strategies to Benchmark",
            options=[
                RetrievalMode.SEMANTIC.value,
                RetrievalMode.BM25.value,
                RetrievalMode.HYBRID.value,
                RetrievalMode.HYBRID_RERANK.value,
            ],
            default=[
                RetrievalMode.SEMANTIC.value,
                RetrievalMode.BM25.value,
                RetrievalMode.HYBRID.value,
                RetrievalMode.HYBRID_RERANK.value,
            ],
        )

    if st.button("Run Benchmark", type="primary", disabled=not documents or not selected_modes):
        try:
            parsed = json.loads(raw_dataset)
            samples = [EvalSample(**item) for item in parsed]
            modes = [RetrievalMode(m) for m in selected_modes]
        except Exception as exc:
            st.error(f"Invalid dataset JSON: {exc}")
            return

        with st.spinner("Running retrieval benchmark across selected strategies..."):
            st.session_state.last_eval_results = client.evaluate_retrieval(
                samples=samples, top_k=eval_k, modes=modes
            )

    if not documents:
        st.info("Index at least one document before running retrieval benchmarks.")

    if st.session_state.last_eval_results:
        metrics_list = st.session_state.last_eval_results
        rows = [
            {
                "Strategy": m.mode,
                f"Hit@{m.top_k}": m.hit_rate_at_k,
                "MRR": m.mrr,
                f"Precision@{m.top_k}": m.precision_at_k,
                f"Recall@{m.top_k}": m.recall_at_k,
                "Avg Latency (ms)": m.avg_latency_ms,
            }
            for m in metrics_list
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        # Bar chart comparing core retrieval quality metrics
        chart_data = {
            "Strategy": [m.mode for m in metrics_list],
            "Hit Rate@K": [m.hit_rate_at_k for m in metrics_list],
            "MRR": [m.mrr for m in metrics_list],
            "Precision@K": [m.precision_at_k for m in metrics_list],
        }
        st.bar_chart(chart_data, x="Strategy")

        with st.expander("Per-Query Breakdown"):
            for m in metrics_list:
                st.markdown(f"**Mode:** `{m.mode}`")
                st.dataframe(m.per_sample, use_container_width=True, hide_index=True)


def main() -> None:
    client = get_client()
    _init_session_state(client)

    # Apply chosen Purple & White Light/Dark stylesheet immediately
    st.markdown(get_theme_css(dark_mode=st.session_state.dark_mode), unsafe_allow_html=True)

    documents = client.list_documents()
    retrieval_mode, top_k, use_memory, verify_answer, doc_filter_ids = _render_sidebar(
        client, documents
    )

    _render_status_banner(client, documents)

    tab_chat, tab_studio, tab_report, tab_docs, tab_eval = st.tabs(
        ["Chat", "Summarize & Compare", "Research Report", "Documents", "Evaluation"]
    )

    with tab_chat:
        _render_chat_tab(
            client=client,
            documents=documents,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            use_memory=use_memory,
            verify_answer=verify_answer,
            doc_filter_ids=doc_filter_ids,
        )
    with tab_studio:
        _render_research_studio_tab(client, documents)
    with tab_report:
        _render_report_tab(client, documents)
    with tab_docs:
        _render_documents_tab(client, documents)
    with tab_eval:
        _render_evaluation_tab(client, documents)


if __name__ == "__main__":
    main()
