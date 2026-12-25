import streamlit as st

from vaidh.core.access import NOT_AVAILABLE, visible_versions
from vaidh.core.cache import cached_claim, cached_comparison, switch_active_version
from vaidh.core.registry import Citation
from vaidh.review.minutes import SECTIONS, build_minutes, load_meeting
from vaidh.ui.common import get_cache, get_registry, missing, section, shared_json

FIELDS = ("status", "amount", "payment_date")
REPLY_ID = "matter-a-response"
CLAIMS_REPORT = "reports/claims_eval.json"
CONTEXT = 2


def open_citation(matter_id: str, value: dict, key: str) -> None:
    if value["citation"] is None:
        st.caption("no sentence (value not stated)")
        return
    if st.button("open", key=key):
        resolved = get_registry().resolve(Citation(**value["citation"]), matter_id)
        st.info(
            f"“{' '.join(resolved['text'].split())}” — {resolved['document_id']} {resolved['version_id']}, "
            f"page {resolved['page']}, offsets {value['citation']['offset_start']}–{value['citation']['offset_end']}"
        )


def render_version_switch(matter_id: str) -> None:
    registry = get_registry()
    if matter_id != "matter-a":
        st.caption("Client B's reply has one version.")
        return
    versions = sorted(v.version_id for v in visible_versions(registry, matter_id) if v.document_id == REPLY_ID)
    active = registry.active_version(REPLY_ID)
    choice = st.radio("Active reply version for comparison", versions, index=versions.index(active), horizontal=True)
    if choice != active:
        removed = switch_active_version(registry, get_cache(), REPLY_ID, choice)
        st.session_state["invalidated"] = (
            f"Switched to {choice}: {removed} cached comparison/claim result(s) invalidated."
        )
    if "invalidated" in st.session_state:
        st.caption(st.session_state["invalidated"])


def render_comparison(matter_id: str) -> None:
    render_version_switch(matter_id)
    comparison = cached_comparison(get_cache(), get_registry(), matter_id)
    if not comparison["documents"]:
        st.info("No party documents for this client.")
        return
    for document in comparison["documents"]:
        st.markdown(f"**{document['speaker']}** · {document['document_id']} {document['version_id']}")
        columns = st.columns(len(FIELDS))
        for column, field in zip(columns, FIELDS):
            with column:
                value = document[field]
                st.metric(field.replace("_", " "), value["value"])
                open_citation(matter_id, value, f"{document['document_id']}-{document['version_id']}-{field}")
    st.caption("Every value is a party assertion, not a finding.")
    if comparison["disagreements"]:
        st.warning(f"The documents disagree on: {', '.join(comparison['disagreements'])}")
    else:
        st.success("The documents agree on status, amount and payment date.")


def render_claims_report(matter_id: str) -> None:
    report = shared_json(matter_id, CLAIMS_REPORT)
    if not report:
        return missing("uv run python -m scripts.eval_claims")
    rows = [c for c in report["claims"] if c["matter_id"] == matter_id]
    if not rows:
        st.info("The supplied claim checks are all for Client A.")
        return
    st.dataframe(
        [
            {
                k: c[k]
                for k in (
                    "claim_id",
                    "claim",
                    "evidence_document",
                    "evidence_version",
                    "evidence_text",
                    "decision",
                    "reason",
                    "expected",
                )
            }
            for c in rows
        ],
        hide_index=True,
    )
    m = report["metrics"]
    st.caption(
        f"accuracy {m['accuracy']:.2f} · false acceptance {m['false_acceptance_rate']:.2f} · "
        f"supported accepted {m['supported_accepted']}"
    )


def evidence_options(matter_id: str) -> dict[str, dict]:
    comparison = cached_comparison(get_cache(), get_registry(), matter_id)
    options = {}
    for document in comparison["documents"]:
        for s in document["payment_sentences"]:
            label = f"{document['document_id']} {document['version_id']} · {' '.join(s['text'].split())[:80]}"
            options[label] = {
                "document_id": document["document_id"],
                "version_id": document["version_id"],
                "page": s["page"],
                "offset_start": s["offset_start"],
                "offset_end": s["offset_end"],
            }
    return options


def render_claim_checker(matter_id: str) -> None:
    options = evidence_options(matter_id)
    if not options:
        st.info("No payment sentences to cite for this client.")
        return
    claim = st.text_input("Claim", "The reply says that INR 480,000 was paid on 28 March 2026.")
    cited = options[st.selectbox("Cited evidence", list(options))]
    if st.button("Check claim"):
        result = cached_claim(get_cache(), get_registry(), claim, cited, matter_id)
        st.markdown(f"**{result['decision']}** — {result['reason']} (step: {result['step']})")


def render_roles(meeting: dict) -> None:
    spans = meeting["spans"]
    st.dataframe(
        [
            {
                "span": s["span_id"],
                "turn": s["turn_id"],
                "speaker": s["speaker"],
                "predicted role": s["predicted"],
                "confidence": s["confidence"],
                "text": s["text"],
            }
            for s in spans
        ],
        hide_index=True,
        height=300,
    )
    chosen = st.selectbox("Show context for span", [s["span_id"] for s in spans])
    i = next(n for n, s in enumerate(spans) if s["span_id"] == chosen)
    for s in spans[max(0, i - CONTEXT) : i + CONTEXT + 1]:
        line = f"{s['span_id']} · {s['speaker']}: {s['text']}  *({s['predicted']})*"
        st.markdown(f"**→ {line}**" if s["span_id"] == chosen else line)
    st.caption("Roles are predictions of the fine-tuned model in artifacts/models/meeting_roles/.")


def render_minutes(meeting: dict) -> None:
    minutes = build_minutes(meeting)
    for name in SECTIONS:
        entries = minutes[name]
        with st.expander(f"{name.replace('_', ' ').title()} ({len(entries)})", expanded=name == "pending_actions"):
            for e in entries:
                extra = f" — owner: {e['owner']}, deadline: {e['deadline']}" if "owner" in e else ""
                if e["status"] != "open":
                    extra += f" — **{e['status']}** by {e['replaced_by']['span_id']}: {e['replaced_by']['text']}"
                st.markdown(f"- {e['text']}{extra}")
                st.caption(
                    f"{e['span_id']} · {e['turn_id']} · {e['speaker']} · offsets {e['offset_start']}–{e['offset_end']}"
                )


def render_meeting(matter_id: str) -> None:
    meeting = load_meeting(matter_id)
    if meeting is None:
        st.info(f"Meeting transcript, roles and minutes: {NOT_AVAILABLE}.")
        return
    render_roles(meeting)
    minutes_column, documents_column = st.columns([2, 1])
    with minutes_column:
        st.markdown("**Minutes**")
        render_minutes(meeting)
    with documents_column:
        st.markdown("**This client's documents**")
        registry = get_registry()
        for v in visible_versions(registry, matter_id):
            if v.owner == matter_id:
                active = " (active)" if registry.active_version(v.document_id) == v.version_id else ""
                st.markdown(f"- {v.title} · {v.document_id} {v.version_id}{active}")


def render(matter_id: str) -> None:
    section("Documents and comparison", lambda: render_comparison(matter_id))
    section("Claim checks (C01–C09 report)", lambda: render_claims_report(matter_id))
    section("Check a claim", lambda: render_claim_checker(matter_id))
    section("Meeting roles and minutes", lambda: render_meeting(matter_id))
