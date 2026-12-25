import json
import logging

from scripts.eval_search import QUERIES, REFERENCES, query_filters, read_jsonl
from vaidh.ingest.pdf_text import ROOT
from vaidh.search.graph import GRAPH, acts_named, build_graph, save_graph, section_mentions
from vaidh.search.hybrid import search
from vaidh.search.passages import corpus_documents, load_passages

RECORDS = ROOT / "reports" / "graph_records.json"
LOG = ROOT / "logs" / "graph.log"
GRAPH_QUERIES = ("Q01", "Q07", "Q09")
TOP_DOCUMENTS = 6
MAX_RECORDS = 15
STATUTE_DOCUMENTS = {
    "contract_act": "statute-contract-extract",
    "arbitration_conciliation_act": "statute-arbitration-extract",
    "limitation_act": "statute-limitation-extract",
}


def setup_logging() -> None:
    LOG.parent.mkdir(exist_ok=True)
    handler = logging.FileHandler(LOG, mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    for name in ("graph", "build_graph"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
    logging.getLogger("build_graph").addHandler(logging.StreamHandler())


def select_records() -> dict:
    # Reference documents are read here, in a build script, only to choose which records the graph covers.
    queries = {q["query_id"]: q for q in read_jsonl(QUERIES)}
    references = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(REFERENCES)}
    chosen: dict[str, str] = {"statute-contract-extract": "statute named by Q09"}
    for query_id in GRAPH_QUERIES:
        for ref in references[query_id]:
            chosen.setdefault(ref["document_id"], f"reference document of {query_id}")
        query = queries[query_id]
        results = search("hybrid", query["question"], query_filters(query), TOP_DOCUMENTS, dedupe=True)
        for r in results:
            chosen.setdefault(r["document_id"], f"top {TOP_DOCUMENTS} hybrid document for {query_id}")
    return chosen


def add_cited_statutes(chosen: dict[str, str]) -> None:
    passages = [p for p in load_passages() if p["document_id"] in chosen]
    cited = {m.section.split(":")[0] for p in passages for m in section_mentions(p["text"], p["passage_id"])}
    for act, document_id in STATUTE_DOCUMENTS.items():
        if act in cited and document_id not in chosen:
            chosen[document_id] = f"statute cited by a selected judgment ({act})"


def main() -> None:
    setup_logging()
    log = logging.getLogger("build_graph")
    chosen = select_records()
    add_cited_statutes(chosen)
    assert 10 <= len(chosen) <= MAX_RECORDS, f"{len(chosen)} records selected"
    documents = [corpus_documents()[d] for d in chosen]
    passages = [p for p in load_passages() if p["document_id"] in chosen]
    graph = build_graph(documents, passages)
    save_graph(graph)
    kinds = {}
    for _, data in graph.nodes(data=True):
        kinds[data["kind"]] = kinds.get(data["kind"], 0) + 1
    relations = {}
    for _, _, data in graph.edges(data=True):
        relations[data["relation"]] = relations.get(data["relation"], 0) + 1
    RECORDS.write_text(
        json.dumps(
            {
                "queries": GRAPH_QUERIES,
                "records": [
                    {"document_id": d, "title": corpus_documents()[d]["title"], "why": why} for d, why in chosen.items()
                ],
                "acts_named_per_record": {d: sorted(acts_named(corpus_documents()[d]["text"])) for d in chosen},
                "nodes": kinds,
                "edges": relations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log.info(f"{len(chosen)} records; nodes {kinds}; edges {relations}; saved {GRAPH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
