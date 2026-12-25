from vaidh.core.metrics import dedupe_by_document
from vaidh.search.dense import DenseIndex
from vaidh.search.filters import apply_filters
from vaidh.search.passages import load_passages, passages_by_id
from vaidh.search.sparse import SparseIndex

RRF_K = 60
POOL = 100
# Top judgments often repeat; fetching 4x k usually leaves k distinct documents after dedupe.
DEDUPE_FETCH_FACTOR = 4
METHODS = ("sparse", "dense", "hybrid")
DISPLAY_FIELDS = (
    "title",
    "court",
    "decision_date",
    "document_type",
    "text_sha256",
    "offset_start",
    "offset_end",
    "text",
    "word_count",
    "pdf_page",
    "original_pdf",
)

_indexes: dict[str, SparseIndex | DenseIndex] = {}


def get_index(name: str) -> SparseIndex | DenseIndex:
    if name not in _indexes:
        _indexes[name] = SparseIndex.load() if name == "sparse" else DenseIndex.load()
    return _indexes[name]


def reciprocal_rank_fusion(rankings: list[list[tuple[str, float]]], k: int) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (passage_id, _) in enumerate(ranking, start=1):
            fused[passage_id] = fused.get(passage_id, 0.0) + 1 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]


def hybrid_search(query: str, candidate_ids: list[str], k: int) -> list[tuple[str, float]]:
    sparse = get_index("sparse").search(query, candidate_ids, POOL)
    dense = get_index("dense").search(query, candidate_ids, POOL)
    return reciprocal_rank_fusion([sparse, dense], k)


def rank(method: str, query: str, candidate_ids: list[str], k: int) -> list[tuple[str, float]]:
    if method == "hybrid":
        return hybrid_search(query, candidate_ids, k)
    if method in ("sparse", "dense"):
        return get_index(method).search(query, candidate_ids, k)
    raise ValueError(f"unknown search method {method!r}; expected one of {METHODS}")


def to_result(passage_id: str, rank_number: int, score: float, method: str) -> dict:
    passage = passages_by_id()[passage_id]
    result = {
        "passage_id": passage_id,
        "document_id": passage["document_id"],
        "rank": rank_number,
        "score": score,
        "method": method,
    }
    result.update({field: passage[field] for field in DISPLAY_FIELDS})
    return result


def search_with_report(
    method: str, query: str, filters: dict, k: int = 5, dedupe: bool = False
) -> tuple[list[dict], dict]:
    # Filtering first means the top k is chosen only from passages the filters allow.
    candidate_ids, report = apply_filters(load_passages(), **filters)
    fetch = k * DEDUPE_FETCH_FACTOR if dedupe else k
    ranked = rank(method, query, candidate_ids, fetch)
    results = [to_result(pid, n, score, method) for n, (pid, score) in enumerate(ranked, start=1)]
    if dedupe:
        results = dedupe_by_document(results)[:k]
    return results, report


def search(method: str, query: str, filters: dict, k: int = 5, dedupe: bool = False) -> list[dict]:
    return search_with_report(method, query, filters, k, dedupe)[0]
