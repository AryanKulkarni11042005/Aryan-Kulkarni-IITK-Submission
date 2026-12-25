import streamlit as st

from vaidh.search.graph import GRAPH, path_details
from vaidh.ui.common import missing, shared_json

GRAPH_EVAL = "reports/graph_eval.json"
MENTIONS_NOTE = (
    "“mentions” means the judgment cites the section, not that the court agreed or that the law is unchanged."
)


def graph_available() -> bool:
    return GRAPH.exists()


def render_paths(paths: list[dict]) -> None:
    if not paths:
        st.caption("Graph on: no statute passage reached after filters and client visibility.")
        return
    st.markdown("**Graph paths used**")
    st.caption(MENTIONS_NOTE)
    for path in paths:
        details = path_details(path)
        origin = "query" if path["from_query"] else f"{len(path['via_documents'])} top document(s)"
        with st.expander(f"{path['section']} → {path['passage_id']} (from {origin})"):
            st.markdown(
                f"Statute heading: *{details['heading']}* (offsets {details['heading_offsets'][0]}–"
                f"{details['heading_offsets'][1]})"
            )
            for mention in details["mentions"]:
                for support in mention["supports"][:3]:
                    st.markdown(f"- {mention['document_id']} --mentions--> {path['section']}: “{support['sentence']}”")
                    st.caption(f"{support['passage_id']} · offsets {support['offset_start']}–{support['offset_end']}")


def render_graph_eval(matter_id: str) -> None:
    report = shared_json(matter_id, GRAPH_EVAL)
    if not report:
        return missing("uv run python -m scripts.build_graph && uv run python -m scripts.eval_graph")
    st.caption(f"Graph: {report['graph_size']['nodes']} nodes, {report['graph_size']['edges']} edges. {MENTIONS_NOTE}")
    rows = []
    for query_id, views in report["results"].items():
        for view, row in views.items():
            rows.append(
                {
                    "query": query_id,
                    "view": view,
                    "off R@5": row["off"]["recall_at_5"],
                    "off MRR@5": round(row["off"]["mrr_at_5"], 2),
                    "on R@5": row["on"]["recall_at_5"],
                    "on MRR@5": round(row["on"]["mrr_at_5"], 2),
                    "statute paths before filters": len(row["graph_paths_before_filters"]),
                    "after filters": len(row["graph_paths_after_filters"]),
                }
            )
    st.dataframe(rows, hide_index=True)
    attempts = sorted(report["unsuccessful_path_attempts"], key=lambda a: not a.startswith("contract_act"))
    st.caption("Unsuccessful path attempts: " + "; ".join(attempts[:3]))
