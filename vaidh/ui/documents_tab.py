import hashlib
import json
from collections import defaultdict
from pathlib import Path

import streamlit as st

from vaidh.core.access import SHARED, visible_versions
from vaidh.ingest.pdf_text import ROOT
from vaidh.core.cache import switch_active_version
from vaidh.ui.common import get_cache, get_registry, required_inputs, section
from vaidh.ui.details_section import render_details
from vaidh.ui.pages import cached_read_page, cached_render, page_options

OCR_REPORT = ROOT / "reports" / "ocr_eval.json"
PASSAGES = ROOT / "artifacts" / "passages.jsonl"
UPLOADS = ROOT / "artifacts" / "uploads"
REPLY_ID = "matter-a-response"
METHOD_BANNERS = {"native": st.success, "ocr": st.warning, "failed": st.error}


@st.cache_resource
def load_passages() -> dict[str, list[dict]]:
    by_document: dict[str, list[dict]] = defaultdict(list)
    with open(PASSAGES, encoding="utf-8") as file:
        for line in file:
            passage = json.loads(line)
            by_document[passage["document_id"]].append(passage)
    return dict(by_document)


def render_page_extraction(matter_id: str) -> None:
    options = page_options(matter_id)
    choice = options[st.selectbox("Page", list(options))]
    image_column, text_column = st.columns(2)
    image_column.image(cached_render(matter_id, choice.path, choice.page))
    method, reason, text = cached_read_page(matter_id, choice.path, choice.page, choice.lang)
    with text_column:
        METHOD_BANNERS[method](f"{method}: {reason}")
        st.text_area("Extracted text", text, height=500)


def render_ocr_evaluation() -> None:
    if not OCR_REPORT.exists():
        st.warning("No OCR report yet. Run: uv run python -m scripts.eval_ocr")
        return
    results = json.loads(OCR_REPORT.read_text(encoding="utf-8"))
    st.dataframe(
        [
            {
                "document": r["document_id"],
                "method": r["method"],
                "edits": r["edit_count"],
                "reference length": r["reference_length"],
                "CER %": round(r["cer"] * 100, 2),
                "missing critical strings": ", ".join(r["missing_critical"]) or "none",
            }
            for r in results
        ],
        hide_index=True,
    )
    hindi = next((r for r in results if r["document_id"] == "controlled-ocr-hi"), None)
    if hindi:
        st.caption(
            f"Hindi CER is {hindi['cer'] * 100:.1f}%, but every error is in the invoice code "
            "OCR-2026-004 (read as 000२-2026-004); amounts and नहीं are read correctly."
        )


def save_upload(uploaded, matter_id: str) -> str:
    data = uploaded.getvalue()
    # The hash prefix stops a second file with the same name overwriting a registered one.
    sha_prefix = hashlib.sha256(data).hexdigest()[:12]
    destination = UPLOADS / matter_id / f"{sha_prefix}_{Path(uploaded.name).name}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return str(destination.relative_to(ROOT))


def render_registry_table(matter_id: str) -> None:
    registry = get_registry()
    st.dataframe(
        [
            {
                "document_id": v.document_id,
                "version_id": v.version_id,
                "owner": v.owner,
                "path": v.path,
                "sha256": v.sha256[:12],
                "aliases": ", ".join(a.path for a in v.aliases),
                "active": registry.active_version(v.document_id) == v.version_id,
            }
            for v in visible_versions(registry, matter_id)
        ],
        hide_index=True,
    )


def render_upload(matter_id: str) -> None:
    registry = get_registry()
    own_documents = sorted(
        {v.document_id for v in visible_versions(registry, matter_id) if v.owner == matter_id}
    )
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    revision_of = st.selectbox("This is a corrected copy of…", ["(new document)", *own_documents])
    if uploaded and st.button("Register upload"):
        path = save_upload(uploaded, matter_id)
        target = None if revision_of == "(new document)" else revision_of
        decision, version = registry.register_upload(path, matter_id, target)
        st.success(f"{decision}: {version.document_id} {version.version_id}")
        if decision == "new_version":
            st.info("The new version is not active until you select it.")


def render_duplicate_check() -> None:
    if not st.button("Run Hindi duplicate check"):
        return
    check = required_inputs()["duplicate_check"]
    decision, version = get_registry().register_upload(check["alias"], SHARED)
    st.dataframe(
        [
            {"file": check["original"], "sha256": version.sha256},
            {"file": check["alias"], "sha256": hashlib.sha256((ROOT / check["alias"]).read_bytes()).hexdigest()},
        ],
        hide_index=True,
    )
    st.success(f"{decision}: {version.document_id} {version.version_id}")


def render_registry(matter_id: str) -> None:
    render_registry_table(matter_id)
    render_upload(matter_id)
    render_duplicate_check()


def render_versions(matter_id: str) -> None:
    if matter_id != "matter-a":
        st.info("The corrected-copy demo uses Client A's reply. Client B's reply has one version.")
        return
    registry = get_registry()
    versions = sorted(v.version_id for v in visible_versions(registry, matter_id) if v.document_id == REPLY_ID)
    active = registry.active_version(REPLY_ID)
    choice = st.radio("Active reply version", versions, index=versions.index(active), horizontal=True)
    if choice != active:
        switch_active_version(registry, get_cache(), REPLY_ID, choice)

    if st.button("Create citation to v1 payment sentence"):
        st.session_state["citation"] = registry.cite_sentence(REPLY_ID, "v1", 1, "paid")
    citation = st.session_state.get("citation")
    if citation:
        st.caption(f"Citation: {citation}")
    if st.button("Open citation", disabled=citation is None):
        resolved = registry.resolve(citation, matter_id)
        st.markdown(f"> {resolved['text']}")
        st.caption(f"{resolved['path']} · page {resolved['page']} · version {resolved['version_id']}")
        if resolved["newer_version"]:
            st.warning(
                f"A newer copy exists ({resolved['newer_version']}). "
                f"This citation still opens the original {resolved['version_id']}."
            )


def render_passage(passage: dict) -> None:
    label = (
        f"{passage['passage_id']} · {passage['offset_start']}–{passage['offset_end']} "
        f"· {passage['word_count']} words"
    )
    with st.expander(label):
        st.text(passage["text"])
        if passage["pdf_page"] is None:
            return
        st.caption(f"PDF page {passage['pdf_page']} of {passage['original_pdf']}")
        if st.button("Render PDF page", key=f"render-{passage['passage_id']}"):
            st.image(cached_render(SHARED, passage["original_pdf"], passage["pdf_page"]))


def render_corpus() -> None:
    if not PASSAGES.exists():
        st.warning("No passages yet. Run: uv run python -m scripts.build_passages")
        return
    passages = load_passages()
    all_passages = [p for document in passages.values() for p in document]
    records, words, count = st.columns(3)
    records.metric("Records covered", len(passages))
    words.metric("Words covered", f"{sum(p['word_count'] for p in all_passages):,}")
    count.metric("Passages", f"{len(all_passages):,}")
    document_id = st.selectbox("Document", sorted(passages))
    for passage in passages[document_id]:
        render_passage(passage)


def render(matter_id: str) -> None:
    section("Page extraction", lambda: render_page_extraction(matter_id))
    section("Extracted details", lambda: render_details(matter_id))
    section("OCR evaluation", render_ocr_evaluation)
    section("Document registry", lambda: render_registry(matter_id))
    section("Versions and old citations", lambda: render_versions(matter_id))
    section("Legal corpus", render_corpus)
