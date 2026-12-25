import json
import logging

from scripts.build_graph import GRAPH_QUERIES, LOG
from scripts.eval_search import QUERIES, REFERENCES, query_filters, read_jsonl
from vaidh.core.metrics import doc_mrr_at_k, doc_recall_at_k, mrr_at_k, recall_at_k
from vaidh.ingest.pdf_text import ROOT
from vaidh.search.graph import candidate_sections, graph_search, load_graph, path_details, statute_paths
from vaidh.search.hybrid import search

REPORT = ROOT / "reports" / "graph_eval.json"
K = 5
DOCUMENT_FETCH = 20
PUBLIC = "public-library"
VIEWS = {
    "passage": {"recall_at_5": recall_at_k, "mrr_at_5": mrr_at_k},
    "document": {"recall_at_5": doc_recall_at_k, "mrr_at_5": doc_mrr_at_k},
}


def setup_logging() -> None:
    handler = logging.FileHandler(LOG, mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger = logging.getLogger("graph")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)


def evaluate(query: dict, references: list[dict]) -> tuple[dict, list[dict]]:
    filters = query_filters(query)
    outcome = {}
    for view, metrics in VIEWS.items():
        fetch = K if view == "passage" else DOCUMENT_FETCH
        off = search("hybrid", query["question"], filters, fetch)
        on, paths = graph_search(query["question"], filters, PUBLIC, fetch)
        before = statute_paths(
            load_graph(), candidate_sections(load_graph(), query["question"], [r["passage_id"] for r in off])
        )
        outcome[view] = {
            "graph_paths_before_filters": [f"{p['section']} -> {p['passage_id']}" for p in before],
            "graph_paths_after_filters": [f"{p['section']} -> {p['passage_id']}" for p in paths],
            "off": {m: fn(off, references, K) for m, fn in metrics.items()},
            "on": {m: fn(on, references, K) for m, fn in metrics.items()},
            "on_top5_passage_ids": [r["passage_id"] for r in on[:K]],
        }
    return outcome, paths


def example_path(queries: dict) -> dict | None:
    # Shown without the query's filters so the judgment -> section -> statute chain is visible.
    query = queries["Q01"]["question"]
    hybrid_ids = [r["passage_id"] for r in search("hybrid", query, {}, K)]
    paths = statute_paths(load_graph(), candidate_sections(load_graph(), query, hybrid_ids))
    return next((path_details(p) for p in paths if p["via_documents"]), None)


def print_table(results: dict) -> None:
    print(f"{'query':<6}{'view':<10}{'off R@5':>9}{'off MRR':>9}{'on R@5':>9}{'on MRR':>9}")
    for query_id, views in results.items():
        for view, row in views.items():
            print(
                f"{query_id:<6}{view:<10}{row['off']['recall_at_5']:>9.2f}{row['off']['mrr_at_5']:>9.2f}"
                f"{row['on']['recall_at_5']:>9.2f}{row['on']['mrr_at_5']:>9.2f}"
            )


def main() -> None:
    setup_logging()
    queries = {q["query_id"]: q for q in read_jsonl(QUERIES)}
    references = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(REFERENCES)}
    results, all_paths = {}, {}
    for query_id in GRAPH_QUERIES:
        logging.getLogger("graph").info(f"graph retrieval for {query_id}")
        results[query_id], all_paths[query_id] = evaluate(queries[query_id], references[query_id])
    graph = load_graph()
    print(f"graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print_table(results)
    example = example_path(queries)
    print("\nexample path:", json.dumps(example, indent=2, ensure_ascii=False)[:3000])
    failures = [line.strip() for line in LOG.read_text(encoding="utf-8").splitlines() if "unsuccessful path" in line]
    shown = next(
        (f for f in failures if "contract_act:s56 (from ['sc-8fcec41b4f558d04'])" in f),
        failures[0] if failures else "none logged",
    )
    print("\nunsuccessful path attempt:", shown)
    REPORT.write_text(
        json.dumps(
            {
                "queries": GRAPH_QUERIES,
                "k": K,
                "note": "mentions means the section is cited, not that the court agreed or that the law is unchanged",
                "graph_size": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()},
                "results": results,
                "paths": all_paths,
                "example_path": example,
                "unsuccessful_path_attempts": sorted(set(f.split(" unsuccessful path: ")[1] for f in failures)),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"saved {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
