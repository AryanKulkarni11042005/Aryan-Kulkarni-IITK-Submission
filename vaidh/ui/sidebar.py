import streamlit as st

from vaidh.core.access import visible_versions
from vaidh.ui.common import MATTERS, get_registry


def render_sidebar() -> str:
    matter_id = st.sidebar.selectbox("Client", MATTERS, key="matter_id")
    registry = get_registry()
    document_ids = sorted({v.document_id for v in visible_versions(registry, matter_id)})
    st.sidebar.markdown("**Active versions**")
    st.sidebar.dataframe(
        [{"document": d, "active": registry.active_version(d)} for d in document_ids],
        hide_index=True,
    )
    return matter_id
