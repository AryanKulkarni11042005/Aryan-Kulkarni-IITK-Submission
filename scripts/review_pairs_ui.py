import csv
import html
import json
import shutil
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "reports" / "pairs_review.csv"
BACKUP_PATH = ROOT / "reports" / "pairs_review.original.csv"
DOCUMENTS_PATH = ROOT / "data" / "clean_corpus" / "documents.jsonl"
CONTEXT_CHARS = 800


def load_rows() -> tuple[list[str], list[dict]]:
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def save_rows(fieldnames: list[str], rows: list[dict]) -> None:
    # Write to a temp file first so a crash mid-write can't corrupt the CSV.
    tmp = CSV_PATH.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(CSV_PATH)


@st.cache_resource
def load_documents() -> dict[str, dict]:
    documents = {}
    with DOCUMENTS_PATH.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            documents[record["document_id"]] = {"title": record["title"], "text": record["text"]}
    return documents


def first_unreviewed(rows: list[dict]) -> int:
    for i, row in enumerate(rows):
        if not row["verified"]:
            return i
    return 0


def next_index(rows: list[dict], current: int, only_unreviewed: bool) -> int:
    for i in range(current + 1, len(rows)):
        if not only_unreviewed or not rows[i]["verified"]:
            return i
    return current


def record(fieldnames: list[str], rows: list[dict], verdict: str, reason: str, new_label: int | None = None) -> None:
    row = rows[st.session_state.index]
    if new_label is not None:
        row["label"] = str(new_label)
    row["reason"] = reason
    row["verified"] = verdict
    save_rows(fieldnames, rows)
    st.session_state.index = next_index(rows, st.session_state.index, st.session_state.only_unreviewed)
    st.rerun()


def show_passage(row: dict, documents: dict[str, dict]) -> None:
    document = documents[row["document_id"]]
    text = document["text"]
    start, end = int(row["offset_start"]), int(row["offset_end"])
    # The CSV export can collapse line breaks, so compare with whitespace normalised.
    if " ".join(text[start:end].split()) != " ".join(row["passage_text"].split()):
        st.warning(
            "The CSV passage differs from the document text at these offsets. "
            "The highlighted text below is the document's own."
        )

    before = text[max(0, start - CONTEXT_CHARS) : start]
    after = text[end : end + CONTEXT_CHARS]
    st.markdown(f"**{html.escape(document['title'])}**")
    st.markdown(
        "<div style='white-space: pre-wrap; line-height: 1.6'>"
        f"<span style='opacity: 0.5'>…{html.escape(before)}</span>"
        f"<mark>{html.escape(text[start:end])}</mark>"
        f"<span style='opacity: 0.5'>{html.escape(after)}…</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def show_siblings(rows: list[dict], question_id: str) -> None:
    siblings = [
        {"row": r["row_id"], "role": r["role"], "label": r["label"], "verified": r["verified"], "reason": r["reason"]}
        for r in rows
        if r["question_id"] == question_id
    ]
    st.dataframe(siblings, hide_index=True, width="stretch")


def sidebar(rows: list[dict]) -> None:
    reviewed = [r for r in rows if r["verified"]]
    with st.sidebar:
        st.metric("Reviewed", f"{len(reviewed)} / {len(rows)}")
        st.progress(len(reviewed) / len(rows))
        st.caption(f"yes: {sum(r['verified'] == 'yes' for r in rows)} · no: {sum(r['verified'] == 'no' for r in rows)}")
        st.checkbox("Skip reviewed rows", value=True, key="only_unreviewed")

        row_ids = [r["row_id"] for r in rows]
        chosen = st.selectbox("Jump to row", row_ids, index=st.session_state.index)
        if chosen != row_ids[st.session_state.index]:
            st.session_state.index = row_ids.index(chosen)
            st.rerun()

        st.divider()
        st.markdown(
            "Ask: does this passage help answer the question, even if it hurts the client? "
            "Then it is 1. Same words but a different issue: 0."
        )


def main() -> None:
    st.set_page_config(page_title="Reranker pair review", layout="wide")
    if not BACKUP_PATH.exists():
        shutil.copy(CSV_PATH, BACKUP_PATH)

    fieldnames, rows = load_rows()
    documents = load_documents()
    if "index" not in st.session_state:
        st.session_state.index = first_unreviewed(rows)

    sidebar(rows)
    if all(r["verified"] for r in rows):
        st.success("All rows reviewed. The CSV is saved.")

    row = rows[st.session_state.index]
    label = int(row["label"])
    st.caption(
        f"{row['row_id']} · {row['question_id']} · split: {row['split']} · role: {row['role']} · {row['passage_id']}"
    )
    st.subheader(row["question"])

    left, right = st.columns(2)
    left.markdown(f"**Current label:** {'1 = relevant' if label == 1 else '0 = not relevant'}")
    right.markdown(f"**Reviewed:** {row['verified'] or 'not yet'}")
    reason = st.text_input(
        "Reason (edit it if you change the label)", value=row["reason"], key=f"reason_{row['row_id']}"
    )

    show_passage(row, documents)
    st.divider()

    other = 1 - label
    accept, flip, drop, back, forward = st.columns([3, 3, 3, 1, 1])
    if accept.button("Label is correct", type="primary", width="stretch"):
        record(fieldnames, rows, "yes", reason)
    if flip.button(f"Change label to {other} and accept", width="stretch"):
        record(fieldnames, rows, "yes", reason, new_label=other)
    if drop.button("Unsure, drop this row", width="stretch"):
        record(fieldnames, rows, "no", reason)
    if back.button("Back", width="stretch"):
        st.session_state.index = max(0, st.session_state.index - 1)
        st.rerun()
    if forward.button("Next", width="stretch"):
        st.session_state.index = min(len(rows) - 1, st.session_state.index + 1)
        st.rerun()

    st.markdown("**All rows for this question**")
    show_siblings(rows, row["question_id"])


main()
