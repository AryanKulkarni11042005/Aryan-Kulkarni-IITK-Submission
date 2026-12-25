import json
import random
from pathlib import Path

from rank_bm25 import BM25Okapi

from vaidh.search.sparse import tokenize

QUESTIONS = Path(__file__).with_name("questions.json")
HARD_NEGATIVES = 2
# Hand-picked key terms per question: document frequency alone rated "differ" rarer than "plaint".
MIN_SHARED_TERMS = 2
SEED = 13


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


class NegativePool:
    def __init__(self, passages: list[dict]) -> None:
        self.passages = passages
        self.tokens = [set(tokenize(p["text"])) for p in passages]
        self.bm25 = BM25Okapi([tokenize(p["text"]) for p in passages])

    def shared_terms(self, key_terms: list[str], i: int) -> list[str]:
        return [t for t in key_terms if t in self.tokens[i]]

    def hard_negatives(
        self, question: dict, excluded_documents: set[str], count: int = HARD_NEGATIVES
    ) -> list[tuple[dict, int, list[str]]]:
        scores = self.bm25.get_scores(tokenize(question["question"]))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        picked: list[tuple[dict, int, list[str]]] = []
        for min_shared in (MIN_SHARED_TERMS, 1):
            for rank, i in enumerate(ranked, start=1):
                passage = self.passages[i]
                used = excluded_documents | {p["document_id"] for p, _, _ in picked}
                shared = self.shared_terms(question["key_terms"], i)
                if passage["document_id"] not in used and len(shared) >= min_shared:
                    picked.append((passage, rank, shared))
                if len(picked) == count:
                    return picked
        return picked

    def easy_negative(self, question: dict, excluded_documents: set[str]) -> dict:
        candidates = [
            p
            for i, p in enumerate(self.passages)
            if p["document_id"] not in excluded_documents and not self.shared_terms(question["key_terms"], i)
        ]
        return random.Random(f"{SEED}-{question['question_id']}").choice(candidates)


def active_rows(rows: list[dict]) -> list[dict]:
    replaced = {r["replaces"] for r in rows if r.get("replaces")}
    return [r for r in rows if r["row_id"] not in replaced]


def leaked_rows(rows: list[dict]) -> list[dict]:
    train_families = {r["case_family_id"] for r in rows if r["split"] == "train"}
    return [r for r in rows if r["split"] == "val" and r["case_family_id"] in train_families]


def assert_no_family_leak(rows: list[dict]) -> None:
    leaks = leaked_rows(rows)
    assert not leaks, "validation rows share a case family with training rows: " + ", ".join(
        f"{r['row_id']} ({r['case_family_id']})" for r in leaks
    )


def used_rows(rows: list[dict]) -> list[dict]:
    used = [r for r in rows if r["verified"] == "yes"]
    replaced = {r["replaces"] for r in rows if r.get("replaces")}
    reused = sorted(replaced & {r["row_id"] for r in used})
    assert not reused, f"replaced rows marked verified = yes: {reused}"
    assert_no_family_leak(used)
    return used
