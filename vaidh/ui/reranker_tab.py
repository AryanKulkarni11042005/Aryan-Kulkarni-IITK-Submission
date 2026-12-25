import csv
import io

import streamlit as st

from vaidh.rerank.reranker import RERANKERS, Reranker, rerank
from vaidh.search.hybrid import search
from vaidh.search.passages import passages_by_id
from vaidh.ui.common import missing, section, shared_json, shared_jsonl, shared_text

PAIRS = "reports/pairs_review.csv"
SETTINGS = "reports/reranker_settings.json"
EVAL = "reports/rerank_eval.json"
SCORES = "predictions/rerank_scores.jsonl"
LOG = "logs/reranker_training.log"
POOL = 20
SHOWN = 10


@st.cache_resource(show_spinner="Loading reranker…")
def cached_reranker(name: str) -> Reranker | None:
    path = RERANKERS[name]
    return Reranker(path) if (path / "config.json").exists() else None


def render_pairs(matter_id: str) -> None:
    text = shared_text(matter_id, PAIRS)
    if not text:
        return missing("uv run python -m scripts.build_rerank_pairs")
    rows = list(csv.DictReader(io.StringIO(text)))
    used = [r for r in rows if r["verified"] == "yes"]
    st.caption(
        f"{len(rows)} rows, {len(used)} verified = yes (only these are used for training). "
        "Checking method: read each passage in its document context."
    )
    st.dataframe(
        [
            {
                k: r[k]
                for k in (
                    "row_id",
                    "question_id",
                    "split",
                    "role",
                    "label",
                    "verified",
                    "replaces",
                    "passage_id",
                    "case_family_id",
                    "question",
                )
            }
            for r in rows
        ],
        hide_index=True,
        height=300,
    )


def render_settings(matter_id: str) -> None:
    settings = shared_json(matter_id, SETTINGS)
    if not settings:
        return missing("uv run python -m scripts.train_reranker")
    chosen = settings["preferred"]
    st.markdown(
        f"**Chosen:** {chosen['config']} settings, lr {chosen['lr']:g}, {chosen['epochs']} epochs "
        f"(validation MRR@5 {chosen['val_mrr_at_5']}, validation loss {chosen['val_loss']}). "
        f"Both final models trained with these settings on {settings['final_training']['pair_count']} pairs."
    )
    st.caption(
        f"Selection: {settings['selection']}. Base model without fine-tuning: "
        f"MRR@5 {settings['base_model_validation']['val_mrr_at_5']}, "
        f"loss {settings['base_model_validation']['val_loss']}."
    )
    st.markdown("**Validation grid**")
    st.dataframe(settings["grid"], hide_index=True)
    st.markdown("**Ablation**")
    st.json(settings["ablation"])
    with st.expander("Settings file"):
        st.json(settings)
    log = shared_text(matter_id, LOG)
    if log:
        with st.expander("Training log"):
            st.code(log, language=None)


def render_eval_table(matter_id: str) -> None:
    report = shared_json(matter_id, EVAL)
    if not report:
        return missing("uv run python -m scripts.eval_reranker")
    st.caption(report["pool"])
    for view in ("passage", "document"):
        st.markdown(f"**{view.title()} view**")
        rows = [
            {"query": q, **{f"{o} {m}": round(r[view][o][m], 2) for o in r[view] for m in ("recall_at_5", "mrr_at_5")}}
            for q, r in [*report["queries"].items(), ("average", report["averages"])]
        ]
        st.dataframe(rows, hide_index=True)


def order_rows(results: list[dict], score_field: str) -> list[dict]:
    return [
        {"rank": r["rank"], "passage": r["passage_id"], "title": r["title"][:50], "score": round(r[score_field], 4)}
        for r in results[:SHOWN]
    ]


def render_stored_order(matter_id: str) -> None:
    scores = shared_jsonl(matter_id, SCORES)
    if not scores:
        return missing("uv run python -m scripts.eval_reranker")
    query_id = st.selectbox("Public question", sorted({s["query_id"] for s in scores}))
    rows = [s for s in scores if s["query_id"] == query_id]
    by_id = passages_by_id()
    columns = st.columns(3)
    for column, order in zip(columns, ("hybrid", "hardneg", "randneg")):
        ranked = sorted(rows, key=lambda s: s[f"{order}_rank"])[:SHOWN]
        column.markdown(f"**{order}**")
        column.dataframe(
            [
                {
                    "rank": s[f"{order}_rank"],
                    "passage": s["passage_id"],
                    "title": by_id[s["passage_id"]]["title"][:40],
                    "score": round(s[f"{order}_score"], 4),
                }
                for s in ranked
            ],
            hide_index=True,
        )


def render_live(matter_id: str) -> None:
    question = st.text_input("Rerank your own question (top 20 hybrid passages, no filters)")
    if not question or not st.button("Rerank"):
        return
    results = search("hybrid", question, {}, POOL)
    columns = st.columns(3)
    columns[0].markdown("**hybrid**")
    columns[0].dataframe(order_rows(results, "score"), hide_index=True)
    for column, name in zip(columns[1:], ("hardneg", "randneg")):
        reranker = cached_reranker(name)
        column.markdown(f"**{name}**")
        if reranker is None:
            column.warning(f"reranker {name} not found; showing Hybrid order")
            column.dataframe(order_rows(results, "score"), hide_index=True)
            continue
        column.dataframe(order_rows(rerank(reranker, question, results), "rerank_score"), hide_index=True)


def render(matter_id: str) -> None:
    section("Training pairs", lambda: render_pairs(matter_id))
    section("Settings, grid and chosen model", lambda: render_settings(matter_id))
    section("Q01–Q10: Hybrid vs reranked", lambda: render_eval_table(matter_id))
    section("Result order for one question", lambda: render_stored_order(matter_id))
    section("Live rerank", lambda: render_live(matter_id))
