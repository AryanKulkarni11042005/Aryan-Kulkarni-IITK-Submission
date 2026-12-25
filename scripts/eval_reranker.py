import json

from scripts.eval_search import QUERIES, REFERENCES, petition_query, query_filters, read_jsonl
from vaidh.core.metrics import doc_mrr_at_k, doc_recall_at_k, mrr_at_k, recall_at_k
from vaidh.core.registry import Registry
from vaidh.ingest.pdf_text import ROOT
from vaidh.rerank.reranker import BASE_MODEL, RERANKERS, Reranker, rerank
from vaidh.search.hybrid import search

REPORT = ROOT / "reports" / "rerank_eval.json"
PREDICTIONS = ROOT / "predictions" / "rerank_scores.jsonl"
POOL = 20
K = 5
ORDERS = ("hybrid", "hardneg", "randneg", "base")
VIEWS = {
    "passage": {"recall_at_5": recall_at_k, "mrr_at_5": mrr_at_k},
    "document": {"recall_at_5": doc_recall_at_k, "mrr_at_5": doc_mrr_at_k},
}


def hybrid_pools(registry: Registry) -> dict[str, dict]:
    pools = {}
    for query in read_jsonl(QUERIES):
        if query["input_type"] == "petition":
            query, _ = petition_query(query, registry)
        # Graph is off: the pool is plain hybrid with the query's own filters.
        pools[query["query_id"]] = {
            "question": query["question"],
            "results": search("hybrid", query["question"], query_filters(query), POOL),
        }
    return pools


def reranked_orders(pools: dict[str, dict]) -> dict[str, dict[str, list[dict]]]:
    orders = {q: {"hybrid": p["results"]} for q, p in pools.items()}
    sources = {"hardneg": RERANKERS["hardneg"], "randneg": RERANKERS["randneg"], "base": BASE_MODEL}
    for name, source in sources.items():
        reranker = Reranker(source)
        for query_id, pool in pools.items():
            orders[query_id][name] = rerank(reranker, pool["question"], pool["results"])
        reranker.close()
    return orders


def scores(orders: dict[str, list[dict]], references: list[dict]) -> dict:
    return {
        view: {order: {m: fn(results, references, K) for m, fn in metrics.items()} for order, results in orders.items()}
        for view, metrics in VIEWS.items()
    }


def averages(per_query: dict[str, dict]) -> dict:
    n = len(per_query)
    return {
        view: {order: {m: sum(q[view][order][m] for q in per_query.values()) / n for m in metrics} for order in ORDERS}
        for view, metrics in VIEWS.items()
    }


def print_table(view: str, per_query: dict[str, dict], means: dict) -> None:
    print(f"\n{view} view (pool of {POOL} hybrid passages)")
    print("query".ljust(8) + "".join(f"{o + ' R@5':>13}{o + ' MRR':>12}" for o in ORDERS))
    for query_id, result in list(per_query.items()) + [("average", means)]:
        print(
            query_id.ljust(8)
            + "".join(f"{result[view][o]['recall_at_5']:>13.2f}{result[view][o]['mrr_at_5']:>12.2f}" for o in ORDERS)
        )


def save_predictions(orders: dict[str, dict[str, list[dict]]]) -> None:
    PREDICTIONS.parent.mkdir(exist_ok=True)
    with open(PREDICTIONS, "w", encoding="utf-8") as file:
        for query_id, by_order in orders.items():
            rank_in = {o: {r["passage_id"]: r for r in by_order[o]} for o in ORDERS[1:]}
            for hybrid in by_order["hybrid"]:
                pid = hybrid["passage_id"]
                record = {
                    "query_id": query_id,
                    "passage_id": pid,
                    "hybrid_rank": hybrid["rank"],
                    "hybrid_score": hybrid["score"],
                }
                for o in ORDERS[1:]:
                    record[f"{o}_rank"] = rank_in[o][pid]["rank"]
                    record[f"{o}_score"] = round(rank_in[o][pid]["rerank_score"], 4)
                file.write(json.dumps(record) + "\n")


def changed_order_example(orders: dict, per_query: dict) -> dict:
    # The query where the hard-negative reranker moved passage MRR@5 the most.
    query_id = max(
        per_query,
        key=lambda q: abs(
            per_query[q]["passage"]["hardneg"]["mrr_at_5"] - per_query[q]["passage"]["hybrid"]["mrr_at_5"]
        ),
    )

    def top(order: str) -> list[str]:
        return [r["passage_id"] for r in orders[query_id][order][:K]]

    return {
        "query_id": query_id,
        "hybrid_top5": top("hybrid"),
        "hardneg_top5": top("hardneg"),
        "randneg_top5": top("randneg"),
        "hardneg_scores": [round(r["rerank_score"], 3) for r in orders[query_id]["hardneg"][:K]],
    }


def main() -> None:
    references = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(REFERENCES)}
    pools = hybrid_pools(Registry.load())
    orders = reranked_orders(pools)
    per_query = {q: scores(orders[q], references[q]) for q in orders}
    means = averages(per_query)
    for view in VIEWS:
        print_table(view, per_query, means)
    example = changed_order_example(orders, per_query)
    print(f"\norder change example: {json.dumps(example, indent=2)}")
    save_predictions(orders)
    REPORT.write_text(
        json.dumps(
            {
                "pool": f"top {POOL} hybrid passages per query, the query's own filters, graph off",
                "k": K,
                "orders": {
                    "hybrid": "hybrid RRF order",
                    "hardneg": str(RERANKERS["hardneg"].relative_to(ROOT)),
                    "randneg": str(RERANKERS["randneg"].relative_to(ROOT)),
                    "base": f"{BASE_MODEL}, not fine-tuned (reference only)",
                },
                "queries": per_query,
                "averages": means,
                "order_change_example": example,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {REPORT.relative_to(ROOT)} and {PREDICTIONS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
