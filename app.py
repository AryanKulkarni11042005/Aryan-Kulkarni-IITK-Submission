import streamlit as st

from vaidh.ui import documents_tab, reliability_tab, reranker_tab, review_tab, search_tab
from vaidh.ui.sidebar import render_sidebar

st.set_page_config(page_title="Vaidh", layout="wide")
st.title("Vaidh – legal assistant")

matter_id = render_sidebar()

documents, search, reranker, review, reliability = st.tabs(
    ["1 · Documents", "2 · Search", "3 · Reranker", "4 · Review", "5 · Reliability"]
)
with documents:
    documents_tab.render(matter_id)
with search:
    search_tab.render(matter_id)
with reranker:
    reranker_tab.render(matter_id)
with review:
    review_tab.render(matter_id)
with reliability:
    reliability_tab.render(matter_id)
