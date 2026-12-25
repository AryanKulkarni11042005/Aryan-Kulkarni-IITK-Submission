import hashlib

import streamlit as st

from vaidh.ingest.extract import read_page
from vaidh.ingest.pdf_text import ROOT
from vaidh.rerank import reranker
from vaidh.search.client_files import client_file_search, scope_check
from vaidh.ui.common import MATTERS, get_registry, missing, section, shared_json

PERF = "reports/perf.json"
INVOICE_QUESTION = "What is the status of invoice INV-2026-017?"
FAILURE_UPLOADS = ROOT / "artifacts" / "failure_demo"
GROWTH_NOTE = (
    "First to grow with the corpus: building the dense index (every passage and every answer sentence is encoded "
    "once, linear in corpus size), then BM25 scoring, which scores every candidate passage on each query. Answer "
    "embedding no longer grows with queries because sentence vectors are precomputed. A GPU speeds up encoding "
    "(dense index, sentence vectors, query), the reranker and NLI; it does not help BM25, which is sparse "
    "CPU arithmetic over an inverted index."
)


def render_sentence(s: dict) -> None:
    values = ", ".join(v["text"] for v in s["values"])
    st.markdown(f"- {s['text']}" + (f"  *({values})*" if values else ""))
    st.caption(
        f"{s['document_id']} {s['version_id']} · page {s['page']} · "
        f"offsets {s['offset_start']}–{s['offset_end']} · {s['note']}"
    )


def render_client_search(matter_id: str) -> None:
    question = st.text_input("Question over this client's files and the shared library", INVOICE_QUESTION)
    if not st.button("Ask"):
        return
    result = client_file_search(get_registry(), matter_id, question)
    st.caption("Searched: " + ", ".join(f"{d['document_id']} {d['version_id']}" for d in result["client_documents"]))
    if result["status_statements"]:
        st.markdown("**Payment statements in documents naming that reference**")
        for s in result["status_statements"]:
            render_sentence(s)
    st.markdown("**Other matching sentences**")
    for s in result["client_sentences"]:
        render_sentence(s)
    st.markdown("**Shared library**")
    for r in result["library"]:
        st.caption(f"{r['passage_id']} · {r['title']}")


def render_perf(matter_id: str) -> None:
    report = shared_json(matter_id, PERF)
    if not report:
        return missing("uv run python -m scripts.measure_perf")
    st.caption(report["setup"])
    rows = []
    for variant in ("before", "after"):
        r = report["results"][variant]
        rows.append(
            {
                "variant": variant,
                "cold median ms": r["all_queries"]["cold"]["median_ms"],
                "cold mean ms": r["all_queries"]["cold"]["mean_ms"],
                "warm median ms": r["all_queries"]["warm"]["median_ms"],
                "warm mean ms": r["all_queries"]["warm"]["mean_ms"],
                "model load ms": r["load"]["median_ms"],
                "peak RSS MiB": r["peak_rss_mib"],
            }
        )
    st.dataframe(rows, hide_index=True)
    same = sum(report["identical_answers"].values())
    st.caption(
        f"Before: {report['before']}. After: {report['after']}. Identical answer sentences: {same}/10. "
        f"Hybrid search alone: median {report['results']['after']['search_only']['median_ms']} ms."
    )
    st.caption(f"Hardware: {report['hardware']}")


def render_failure_demo(matter_id: str) -> None:
    uploaded = st.file_uploader("Upload a deliberately corrupt file (any bytes, saved as .pdf)", key="failure_upload")
    if uploaded and st.button("Read page 1"):
        data = uploaded.getvalue()
        path = FAILURE_UPLOADS / matter_id / f"{hashlib.sha256(data).hexdigest()[:12]}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        page = read_page(str(path.relative_to(ROOT)), 1, "en")
        show = st.error if page.method == "failed" else st.success
        show(f"method: {page.method} · failed step: {page.failed_step} · error type: {page.error_type}")
        st.caption(page.reason)
    if st.button("Simulate a missing reranker"):
        saved = reranker.RERANKERS["hardneg"]
        reranker.RERANKERS["hardneg"] = ROOT / "artifacts" / "models" / "missing_reranker"
        try:
            _, warning = reranker.rerank_or_fallback("hardneg", "demo", [])
        finally:
            reranker.RERANKERS["hardneg"] = saved
        st.warning(warning)


def render_switch_check() -> None:
    if not st.button("Run the invoice question for both clients"):
        return
    registry = get_registry()
    results = {m: client_file_search(registry, m, INVOICE_QUESTION) for m in MATTERS}
    rows = []
    for matter_id, other in (("matter-a", "matter-b"), ("matter-b", "matter-a")):
        check = scope_check(registry, results[matter_id], other)
        # Only pass/fail and counts are shown, never the other client's text.
        rows.append(
            {
                "client": matter_id,
                "other client": other,
                "other client's canary": check["canary"],
                "canary absent": check["canary_absent"],
                "other client's sentences found": len(check["other_matter_sentences_found"]),
                "passed": check["passed"],
            }
        )
    st.dataframe(rows, hide_index=True)


def render(matter_id: str) -> None:
    section("Client-file search", lambda: render_client_search(matter_id))
    section("Performance", lambda: render_perf(matter_id))
    section("Failure demo", lambda: render_failure_demo(matter_id))
    section("Client-switch check", render_switch_check)
    section("Growth note", lambda: st.markdown(GROWTH_NOTE))
