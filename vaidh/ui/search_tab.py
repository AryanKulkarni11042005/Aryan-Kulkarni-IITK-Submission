from datetime import date

import streamlit as st

from vaidh.core.access import visible_versions
from vaidh.core.metrics import dedupe_by_document
from vaidh.search.answer import DIRECTION_NOTE, QUOTED_NOTE, answer_question
from vaidh.search.graph import graph_search
from vaidh.search.hybrid import METHODS, search
from vaidh.search.passages import passages_by_id
from vaidh.search.petition import derive_petition_question
from vaidh.ui.common import get_registry, section
from vaidh.ui.graph_section import graph_available, render_graph_eval, render_paths

K = 5
ANY = "(any)"
# Hand-picked from the Q10 analysis in scripts/eval_search.py; public passages only.
FILTER_EXAMPLES = [
    (
        "Misleading word match",
        "sc-ab2a746e4d3deaf9::0031",
        "shares arbitration, certificate, claims, fully, payment, settled but concerns discharge of a "
        "contract by performance, a different issue",
    ),
    (
        "Evidence against the client",
        "sc-d49d61fc4803b680::0019",
        "accord and satisfaction by final settlement",
    ),
]
COURTS = [ANY, "Supreme Court of India"]
DOCUMENT_TYPES = [ANY, "judgment", "statutory_extract"]
STATE = "search_state"
STATUS_BANNERS = {"answered": st.success, "limited": st.warning, "no_answer": st.info}


@st.cache_data(show_spinner="Reading petition…")
def cached_petition_question(matter_id: str, document_id: str, version_id: str, sha256: str) -> dict:
    derived = derive_petition_question(get_registry(), matter_id, document_id)
    return {
        "question": derived.question,
        "triggers": [t.__dict__ for t in derived.triggers],
        "client_position": derived.client_position,
    }


def petition_versions(matter_id: str) -> list:
    registry = get_registry()
    return [
        v
        for v in visible_versions(registry, matter_id)
        if v.owner == matter_id
        and v.document_id.endswith("-petition")
        and registry.active_version(v.document_id) == v.version_id
    ]


def derived_petition(matter_id: str) -> dict | None:
    petitions = petition_versions(matter_id)
    if not petitions:
        return None
    version = petitions[0]
    derived = cached_petition_question(matter_id, version.document_id, version.version_id, version.sha256)
    return {**derived, "document_id": version.document_id, "version_id": version.version_id}


def client_position(matter_id: str) -> str | None:
    derived = derived_petition(matter_id)
    return derived["client_position"] if derived else None


def petition_question(matter_id: str) -> str | None:
    derived = derived_petition(matter_id)
    if not derived:
        st.info("This client has no petition to derive a question from.")
        return None
    version = derived
    st.markdown(f"**Derived question** (from {version['document_id']} {version['version_id']}): {derived['question']}")
    with st.expander("Trigger sentences in the petition"):
        for t in derived["triggers"]:
            st.markdown(
                f"- p{t['page']} · {t['offset_start']}–{t['offset_end']} · cues {t['cues']}: "
                f"{' '.join(t['text'].split())}"
            )
    return derived["question"]


def read_filters() -> dict | None:
    court, cutoff, doc_type = st.columns(3)
    chosen_court = court.selectbox("Court", COURTS)
    date_text = cutoff.text_input("Decided on or before (YYYY-MM-DD)", "")
    chosen_type = doc_type.selectbox("Document type", DOCUMENT_TYPES)
    try:
        decision_date_to = date.fromisoformat(date_text).isoformat() if date_text.strip() else None
    except ValueError:
        st.error(f"'{date_text}' is not a YYYY-MM-DD date.")
        return None
    return {
        "court": None if chosen_court == ANY else chosen_court,
        "decision_date_to": decision_date_to,
        "document_type": None if chosen_type == ANY else chosen_type,
    }


def graph_results(matter_id: str, question: str, filters: dict, dedupe: bool) -> tuple[list[dict], list[dict]]:
    results, paths = graph_search(question, filters, matter_id, K * 4 if dedupe else K)
    return (dedupe_by_document(results)[:K] if dedupe else results), paths


def run_search(matter_id: str, question: str, method: str, filters: dict, dedupe: bool, use_graph: bool) -> None:
    paths = None
    if use_graph:
        results, paths = graph_results(matter_id, question, filters, dedupe)
        method = "hybrid+graph"
    else:
        results = search(method, question, filters, k=K, dedupe=dedupe)
    st.session_state[STATE] = {
        "matter_id": matter_id,
        "question": question,
        "method": method,
        "paths": paths,
        "results": results,
        "answer": answer_question(question, results, client_position(matter_id)),
    }


def citation_caption(label: str, s: dict) -> str:
    quoted = f" · **{QUOTED_NOTE}**" if s["quoted"] else ""
    return (
        f"{label} {s['title']} · {s['document_id']} · {s['passage_id']} · "
        f"offsets {s['offset_start']}–{s['offset_end']} · score {s['score']}{quoted}"
    )


def render_answer(answer: dict) -> None:
    STATUS_BANNERS[answer["status"]](answer["note"])
    st.write(answer["text"])
    for n, s in enumerate(answer["sentences"], start=1):
        st.caption(citation_caption(f"[{n}]", s))


def direction_label(s: dict) -> str:
    if not s["direction"]:
        return "no client position to compare with"
    nli = s["nli"]
    return (
        f"**{s['direction']}** (model judgment: entailment {nli['entailment']:.2f}, "
        f"contradiction {nli['contradiction']:.2f})"
    )


def render_limiting(limiting: list[dict], position: str | None) -> None:
    st.markdown("**Limiting evidence**")
    if not limiting:
        st.caption("No retrieved sentence with a limiting cue passed the relevance threshold.")
        return
    st.caption(
        "Sentences with cue phrases such as no dues, full and final, accord and satisfaction, discharge, "
        "bar, not entitled or cannot."
    )
    if position:
        st.caption(f"Client position: “{position}”. {DIRECTION_NOTE}")
    for s in limiting:
        also = f" (also supporting [{s['supporting_index']}])" if s["supporting_index"] else ""
        st.markdown(f"- {direction_label(s)}: {' '.join(s['text'].split())}")
        st.caption(citation_caption(f"cues {s['limiting_cues']}{also} ·", s))


def render_filter_examples() -> None:
    by_id = passages_by_id()
    for heading, passage_id, note in FILTER_EXAMPLES:
        passage = by_id[passage_id]
        with st.expander(f"{heading}: {passage['title']} · {passage_id}"):
            st.markdown(f"*{note}*")
            st.caption(
                f"offsets {passage['offset_start']}–{passage['offset_end']} · {passage['court']} · "
                f"{passage['decision_date']}"
            )
            st.text(passage["text"])


def render_results(results: list[dict]) -> None:
    if not results:
        st.info("No passages match these filters.")
    for r in results:
        label = (
            f"{r['rank']}. {r['title']} · {r['court'] or 'statute'} · {r['decision_date'] or 'no date'} · "
            f"score {r['score']:.4f}"
        )
        with st.expander(label):
            st.caption(
                f"{r['passage_id']} · offsets {r['offset_start']}–{r['offset_end']}"
                + (f" · PDF page {r['pdf_page']}" if r["pdf_page"] else "")
            )
            st.text(r["text"])


def render_search(matter_id: str) -> None:
    mode = st.radio("Question", ["Type a question", "Derive from the client's petition"], horizontal=True)
    question = st.text_input("Your question") if mode == "Type a question" else petition_question(matter_id)
    method_column, dedupe_column, graph_column = st.columns(3)
    method = method_column.selectbox("Method", METHODS, index=METHODS.index("hybrid"))
    dedupe = dedupe_column.checkbox("One passage per judgment", value=True)
    use_graph = graph_column.toggle("Graph (hybrid + statute links)", value=False, disabled=not graph_available())
    filters = read_filters()
    if st.button("Search", disabled=not question or filters is None):
        run_search(matter_id, question, method, filters, dedupe, use_graph)

    state = st.session_state.get(STATE)
    if state and state["matter_id"] == matter_id:
        st.markdown(f"**Answer** ({state['method']}) to: {state['question']}")
        render_answer(state["answer"])
        render_limiting(state["answer"]["limiting"], client_position(matter_id))
        if state.get("paths") is not None:
            render_paths(state["paths"])
        st.markdown("**Retrieved passages**")
        render_results(state["results"])


def render(matter_id: str) -> None:
    section("Search the public law library", lambda: render_search(matter_id))
    section("Filter examples", render_filter_examples)
    section("Graph evaluation (Q01, Q07, Q09)", lambda: render_graph_eval(matter_id))
