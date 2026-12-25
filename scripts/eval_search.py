import json
import time

from vaidh.core.metrics import (
    MIN_OVERLAP,
    doc_mrr_at_k,
    doc_recall_at_k,
    is_hit,
    mrr_at_k,
    recall_at_k,
)
from vaidh.core.registry import Registry
from vaidh.ingest.pdf_text import ROOT
from vaidh.search.filters import apply_filters
from vaidh.search.hybrid import METHODS, rank, search_with_report
from vaidh.search.passages import load_passages
from vaidh.search.petition import PetitionQuestion, derive_petition_question
from vaidh.search.sparse import tokenize

EVALUATION = ROOT / "data" / "evaluation"
QUERIES = EVALUATION / "retrieval_queries.jsonl"
REFERENCES = EVALUATION / "retrieval_reference_passages.jsonl"
REPORT = ROOT / "reports" / "search_eval.json"
K = 5
FILTER_FIELDS = ("court", "decision_date_to", "document_type")
METRICS = ("recall_at_5", "mrr_at_5")

DOCUMENT_RULE = (
    "Results are deduplicated by document_id, keeping the highest-ranked passage of each document, "
    "before taking the top 5. A result matches a reference when document_id is equal. "
    "Each reference document is counted once."
)
PASSAGE_RULE = (
    f"No deduplication. A result matches a reference when document_id and text_sha256 are equal and the "
    f"character overlap of [offset_start, offset_end) covers at least {MIN_OVERLAP} of the reference span. "
    "Each reference is counted once."
)


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def query_filters(query: dict) -> dict:
    return {field: query.get(field) for field in FILTER_FIELDS}


def warm_up() -> None:
    # Loads indexes and the embedding model so the first query's latency isn't inflated.
    for method in METHODS:
        search_with_report(method, "warm up", query_filters({}), K)


def timed_search(method: str, query: dict, dedupe: bool) -> tuple[list[dict], dict, float]:
    start = time.perf_counter()
    results, report = search_with_report(method, query["question"], query_filters(query), K, dedupe)
    return results, report, round((time.perf_counter() - start) * 1000, 1)


def document_view(method: str, query: dict, references: list[dict]) -> dict:
    results, report, latency_ms = timed_search(method, query, dedupe=True)
    return {
        "recall_at_5": doc_recall_at_k(results, references, K),
        "mrr_at_5": doc_mrr_at_k(results, references, K),
        "top5_document_ids": [r["document_id"] for r in results],
        "top5_passage_ids": [r["passage_id"] for r in results],
        "filter_report": report,
        "latency_ms": latency_ms,
    }


def passage_view(method: str, query: dict, references: list[dict]) -> dict:
    results, report, latency_ms = timed_search(method, query, dedupe=False)
    return {
        "recall_at_5": recall_at_k(results, references, K),
        "mrr_at_5": mrr_at_k(results, references, K),
        "top5_document_ids": [r["document_id"] for r in results],
        "top5_passage_ids": [r["passage_id"] for r in results],
        "missed_references": [i for i, ref in enumerate(references) if not any(is_hit(r, ref) for r in results)],
        "filter_report": report,
        "latency_ms": latency_ms,
    }


def overlapping_passages(reference: dict) -> list[tuple[str, float]]:
    length = reference["offset_end"] - reference["offset_start"]
    overlaps = []
    for passage in load_passages():
        if passage["document_id"] != reference["document_id"] or passage["text_sha256"] != reference["text_sha256"]:
            continue
        overlap = min(passage["offset_end"], reference["offset_end"]) - max(
            passage["offset_start"], reference["offset_start"]
        )
        if overlap > 0:
            overlaps.append((passage["passage_id"], round(overlap / length, 2)))
    return overlaps


def full_ranks(method: str, query: dict, passage_ids: list[str]) -> dict[str, int | None]:
    candidate_ids, _ = apply_filters(load_passages(), **query_filters(query))
    # Hybrid only fuses each method's top POOL, so a passage outside both pools has no hybrid rank.
    order = [pid for pid, _ in rank(method, query["question"], candidate_ids, len(candidate_ids))]
    position = {pid: i for i, pid in enumerate(order, start=1)}
    return {pid: position.get(pid) for pid in passage_ids}


def split_analysis(query: dict, references: list[dict], passage_level: dict) -> list[dict]:
    entries = []
    for method, outcome in passage_level.items():
        for index in outcome["missed_references"]:
            overlaps = overlapping_passages(references[index])
            if len(overlaps) < 2:
                continue
            ranks = full_ranks(method, query, [pid for pid, _ in overlaps])
            entries.append(
                {
                    "query_id": query["query_id"],
                    "method": method,
                    "reference_index": index,
                    "passages": [{"passage_id": pid, "coverage": cov, "rank": ranks[pid]} for pid, cov in overlaps],
                }
            )
    return entries


def petition_query(query: dict, registry: Registry) -> tuple[dict, PetitionQuestion]:
    derived = derive_petition_question(registry, query["matter_id"], query["input_document_id"])
    print(f"\n{query['query_id']}: question derived from {derived.document_id} {derived.version_id}")
    print(f"  question: {derived.question}")
    for t in derived.triggers:
        print(f"  trigger p{t.page} {t.offset_start}-{t.offset_end} {t.cues}: {' '.join(t.text.split())}")
    return {**query, "question": derived.question}, derived


MISLEADING_POOL = 20
MISLEADING_SHOWN = 3
GENERIC_WORDS = {"find", "whether", "where", "that", "disputed", "denied", "further"}


def misleading_candidates(query: dict, references: list[dict]) -> list[dict]:
    # High-ranked passages sharing many question words but matching no reference; they need reading.
    results, _ = search_with_report("hybrid", query["question"], query_filters(query), MISLEADING_POOL)
    words = {w for w in tokenize(query["question"]) if len(w) > 3} - GENERIC_WORDS
    candidates = []
    for result in results:
        if any(is_hit(result, reference) for reference in references):
            continue
        shared = sorted(words & set(tokenize(result["text"])))
        candidates.append(
            {
                "passage_id": result["passage_id"],
                "hybrid_rank": result["rank"],
                "shared_words": shared,
                "text": " ".join(result["text"].split())[:300],
            }
        )
    return sorted(candidates, key=lambda c: (-len(c["shared_words"]), c["hybrid_rank"]))[:MISLEADING_SHOWN]


def print_misleading(candidates: list[dict]) -> None:
    print("  misleading-match candidates (share question words, match no reference):")
    for c in candidates:
        print(f"    {c['passage_id']} hybrid rank {c['hybrid_rank']} shared {c['shared_words']}")
        print(f"      {c['text'][:220]}…")


def print_query(query: dict, document_level: dict, splits: list[dict]) -> None:
    print(f"\n{query['query_id']}: {query['question']}")
    print(f"  filter report: {document_level['sparse']['filter_report']}")
    for method, outcome in document_level.items():
        print(f"  {method:<7} top5 documents: {outcome['top5_document_ids']}")
    for entry in splits:
        cells = ", ".join(
            f"{p['passage_id'].split('::')[1]} cov {p['coverage']:.2f} rank {p['rank']}" for p in entry["passages"]
        )
        print(f"  passage-level miss ({entry['method']}), reference split across passages: {cells}")


def averages(per_query: dict[str, dict]) -> dict:
    return {
        method: {metric: sum(q[method][metric] for q in per_query.values()) / len(per_query) for metric in METRICS}
        for method in METHODS
    }


def print_table(title: str, per_query: dict[str, dict], means: dict) -> None:
    print(f"\n{title}")
    print("query".ljust(8) + "".join(f"{m + ' R@5':>13}{m + ' MRR@5':>14}" for m in METHODS))
    for query_id, methods in per_query.items():
        print(
            query_id.ljust(8)
            + "".join(f"{methods[m]['recall_at_5']:>13.2f}{methods[m]['mrr_at_5']:>14.2f}" for m in METHODS)
        )
    print(
        "average".ljust(8) + "".join(f"{means[m]['recall_at_5']:>13.2f}{means[m]['mrr_at_5']:>14.2f}" for m in METHODS)
    )


def main() -> None:
    references = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(REFERENCES)}
    registry = Registry.load()
    warm_up()
    document_level, passage_level, splits, petition, misleading = {}, {}, [], {}, []
    for query in read_jsonl(QUERIES):
        query_id = query["query_id"]
        refs = references[query_id]
        if query["input_type"] == "petition":
            query, derived = petition_query(query, registry)
            petition = {
                "query_id": query_id,
                "question": derived.question,
                "document_id": derived.document_id,
                "version_id": derived.version_id,
                "triggers": [t.__dict__ for t in derived.triggers],
            }
            misleading = misleading_candidates(query, refs)
        document_level[query_id] = {m: document_view(m, query, refs) for m in METHODS}
        passage_level[query_id] = {m: passage_view(m, query, refs) for m in METHODS}
        query_splits = split_analysis(query, refs, passage_level[query_id])
        splits.extend(query_splits)
        print_query(query, document_level[query_id], query_splits)
        if query["input_type"] == "petition":
            print_misleading(misleading)

    document_means, passage_means = averages(document_level), averages(passage_level)
    print_table("Document level (main): dedupe by document_id, match on document_id", document_level, document_means)
    print_table(f"Passage level: no dedupe, overlap >= {MIN_OVERLAP} of reference span", passage_level, passage_means)

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(
        json.dumps(
            {
                "k": K,
                "petition_question": petition,
                "misleading_match_candidates": misleading,
                "document_level": {"rule": DOCUMENT_RULE, "queries": document_level, "averages": document_means},
                "passage_level": {
                    "rule": PASSAGE_RULE,
                    "min_overlap": MIN_OVERLAP,
                    "queries": passage_level,
                    "averages": passage_means,
                    "split_reference_misses": splits,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
