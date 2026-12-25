from dataclasses import dataclass

import streamlit as st
from PIL import Image

from vaidh.core.access import visible_versions
from vaidh.ingest.entities import Entity, extract_entities
from vaidh.ingest.extract import read_page
from vaidh.ingest.ocr import render_page
from vaidh.ui.common import get_registry, required_inputs

PREVIEW_DPI = 150


@dataclass(frozen=True)
class PageChoice:
    document_id: str
    version_id: str
    path: str
    page: int
    lang: str


# matter_id is part of every cache key so cached outputs of private files stay per client.
@st.cache_data(show_spinner="Reading page…")
def cached_read_page(matter_id: str, path: str, page: int, lang: str) -> tuple[str, str, str]:
    result = read_page(path, page, lang)
    return result.method, result.reason, result.text


@st.cache_data(show_spinner="Rendering page…")
def cached_render(matter_id: str, path: str, page: int) -> Image.Image:
    return render_page(path, page, dpi=PREVIEW_DPI)


@st.cache_data(show_spinner="Finding details…")
def cached_entities(matter_id: str, choice: PageChoice) -> list[Entity]:
    _, _, text = cached_read_page(matter_id, choice.path, choice.page, choice.lang)
    return extract_entities(text, choice.document_id, choice.version_id, choice.page, choice.lang)


def page_options(matter_id: str) -> dict[str, PageChoice]:
    visible = visible_versions(get_registry(), matter_id)
    by_path = {version.path: version for version in visible}
    options = {}
    for sample in required_inputs()["pdf_processing_samples"]:
        version = by_path.get(sample["path"])
        if version is None:
            continue
        for page in sample["pages"]:
            options[f"{sample['path']} · p{page}"] = PageChoice(
                version.document_id, version.version_id, version.path, page, sample["language"]
            )
    for version in visible:
        if version.owner == matter_id and version.path.endswith(".pdf"):
            lang = version.language if version.language in ("en", "hi") else "en"
            options[f"{version.document_id} {version.version_id} · p1"] = PageChoice(
                version.document_id, version.version_id, version.path, 1, lang
            )
    return options
