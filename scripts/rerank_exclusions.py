import json
import logging
from collections import defaultdict

from vaidh.ingest.pdf_text import ROOT
from vaidh.search.passages import load_passages
from vaidh.search.sparse import tokenize

SPLITS = ROOT / "data" / "clean_corpus" / "splits.jsonl"
REFERENCES = ROOT / "data" / "evaluation" / "retrieval_reference_passages.jsonl"
CLAIMS = ROOT / "data" / "references" / "claim_checks.jsonl"
QUERIES = ROOT / "data" / "evaluation" / "retrieval_queries.jsonl"
NGRAM = 8
MAX_QUERY_JACCARD = 0.5


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def reference_texts() -> list[str]:
    texts = [p["exact_text"] for r in read_jsonl(REFERENCES) for p in r["relevant_passages"]]
    return texts + [c["cited_evidence"]["exact_text"] for c in read_jsonl(CLAIMS)]


def reference_documents() -> set[str]:
    documents = {p["document_id"] for r in read_jsonl(REFERENCES) for p in r["relevant_passages"]}
    return documents | {c["cited_evidence"]["document_id"] for c in read_jsonl(CLAIMS)}


def word_ngrams(text: str) -> set[tuple[str, ...]]:
    words = text.lower().split()
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def train_families() -> dict[str, list[str]]:
    # A family qualifies only if every document in it is split=train, so no family straddles splits.
    families: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(SPLITS):
        families[row["case_family_id"]].append(row)
    return {
        family: [row["document_id"] for row in rows]
        for family, rows in families.items()
        if all(row["split"] == "train" for row in rows)
    }


def eligible_passages(log: logging.Logger) -> dict[str, list[dict]]:
    families = train_families()
    referenced = reference_documents()
    reference_ngrams = set().union(*(word_ngrams(t) for t in reference_texts()))
    family_of = {doc: family for family, docs in families.items() for doc in docs}
    dropped_families = {family_of[d] for d in referenced if d in family_of}
    by_family: dict[str, list[dict]] = defaultdict(list)
    counts = {"not_train": 0, "reference_document": 0, "reference_ngram": 0, "kept": 0}
    for passage in load_passages():
        family = family_of.get(passage["document_id"])
        if family is None:
            counts["not_train"] += 1
        elif family in dropped_families:
            counts["reference_document"] += 1
        elif word_ngrams(passage["text"]) & reference_ngrams:
            counts["reference_ngram"] += 1
        else:
            counts["kept"] += 1
            by_family[family].append(passage)
    log.info(f"exclusion: {counts}; reference documents dropped: {sorted(referenced)}")
    return by_family


def public_queries() -> list[str]:
    return [q["question"] for q in read_jsonl(QUERIES)]


def jaccard(a: str, b: str) -> float:
    x, y = set(tokenize(a)), set(tokenize(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def assert_not_near_public(questions: list[str]) -> float:
    worst = max(jaccard(q, p) for q in questions for p in public_queries())
    assert worst < MAX_QUERY_JACCARD, f"a question is near-identical to a public query (Jaccard {worst:.2f})"
    return worst
