import html
from collections import defaultdict

import streamlit as st

from vaidh.ingest.entities import Entity
from vaidh.ui.pages import PageChoice, cached_entities, cached_read_page, cached_render, page_options

CONTEXT_CHARS = 75
LABEL_ORDER = ["AMOUNT", "DATE", "LAW_REF", "REFERENCE_ID", "PERSON", "ORG"]
BUTTONS_PER_ROW = 4
SELECTED = "selected_entity"


def entity_key(entity: Entity) -> tuple:
    return (entity.document_id, entity.version_id, entity.page, entity.offset_start, entity.offset_end)


def grouped(entities: list[Entity]) -> dict[str, list[Entity]]:
    groups: dict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        groups[entity.label].append(entity)
    return {label: groups[label] for label in LABEL_ORDER if label in groups}


def render_buttons(entities: list[Entity]) -> None:
    for label, members in grouped(entities).items():
        st.markdown(f"**{label}**")
        columns = st.columns(BUTTONS_PER_ROW)
        for i, entity in enumerate(members):
            button_label = f"{label} · {' '.join(entity.text.split())}"
            key = "entity-" + "-".join(map(str, entity_key(entity)))
            if columns[i % BUTTONS_PER_ROW].button(button_label, key=key):
                st.session_state[SELECTED] = entity_key(entity)


def highlighted_context(text: str, entity: Entity) -> str:
    start = max(0, entity.offset_start - CONTEXT_CHARS)
    end = min(len(text), entity.offset_end + CONTEXT_CHARS)
    parts = [
        html.escape(text[start : entity.offset_start]),
        f"<mark>{html.escape(entity.text)}</mark>",
        html.escape(text[entity.offset_end : end]),
    ]
    return "…" + "".join(parts).replace("\n", "<br>") + "…"


def render_entity_detail(matter_id: str, choice: PageChoice, entity: Entity) -> None:
    _, _, text = cached_read_page(matter_id, choice.path, choice.page, choice.lang)
    image_column, detail_column = st.columns(2)
    image_column.image(cached_render(matter_id, choice.path, choice.page))
    with detail_column:
        # Escaped above, so only the <mark> and <br> tags are rendered as HTML.
        st.markdown(highlighted_context(text, entity), unsafe_allow_html=True)
        st.caption(
            f"{entity.label} · document {entity.document_id} · version {entity.version_id} · "
            f"page {entity.page} · offsets {entity.offset_start}–{entity.offset_end} · source {entity.source}"
        )


def render_details(matter_id: str) -> None:
    options = page_options(matter_id)
    choice = options[st.selectbox("Document page", list(options), key="details_page")]
    entities = cached_entities(matter_id, choice)
    if not entities:
        st.info("No details found on this page.")
        return
    render_buttons(entities)
    selected = next((e for e in entities if entity_key(e) == st.session_state.get(SELECTED)), None)
    if selected:
        render_entity_detail(matter_id, choice, selected)
