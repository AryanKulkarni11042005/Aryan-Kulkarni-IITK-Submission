import json
from collections.abc import Callable

import streamlit as st

from vaidh.core.access import SHARED, read_owned_file
from vaidh.core.cache import ResultCache
from vaidh.core.registry import Registry
from vaidh.ingest.pdf_text import ROOT

MATTERS = ["matter-a", "matter-b"]
REQUIRED_INPUTS = ROOT / "data" / "required_inputs.json"


def get_registry() -> Registry:
    # One registry per browser session, so uploads and active versions persist across reruns.
    if "registry" not in st.session_state:
        st.session_state["registry"] = Registry.load()
    return st.session_state["registry"]


@st.cache_data
def required_inputs() -> dict:
    return json.loads(REQUIRED_INPUTS.read_text(encoding="utf-8"))


def section(title: str, render: Callable[[], None]) -> None:
    st.subheader(title)
    try:
        render()
    except Exception as error:
        st.error(f"{title} failed: {type(error).__name__}: {error}")


def get_cache() -> ResultCache:
    if "result_cache" not in st.session_state:
        st.session_state["result_cache"] = ResultCache()
    return st.session_state["result_cache"]


def shared_json(matter_id: str, relative: str) -> dict | list | None:
    text = read_owned_file(matter_id, SHARED, ROOT / relative)
    return json.loads(text) if text else None


def shared_jsonl(matter_id: str, relative: str) -> list[dict]:
    text = read_owned_file(matter_id, SHARED, ROOT / relative)
    return [json.loads(line) for line in text.splitlines() if line.strip()] if text else []


def shared_text(matter_id: str, relative: str) -> str | None:
    return read_owned_file(matter_id, SHARED, ROOT / relative)


def missing(command: str) -> None:
    st.warning(f"Not built yet. Run: {command}")
