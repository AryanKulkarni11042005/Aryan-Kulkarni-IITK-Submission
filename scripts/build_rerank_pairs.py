import csv
import json
import logging
import sys

from scripts.rerank_exclusions import assert_not_near_public, eligible_passages
from vaidh.ingest.pdf_text import ROOT
from vaidh.rerank.training_data import NegativePool, assert_no_family_leak, load_questions
from vaidh.search.passages import passages_by_id

OUT_DIR = ROOT / "artifacts" / "rerank"
PAIRS = OUT_DIR / "candidate_pairs.jsonl"
REVIEW = ROOT / "reports" / "pairs_review.csv"
LOG = ROOT / "logs" / "rerank_pairs.log"
FIELDS = [
    "row_id",
    "question_id",
    "question",
    "role",
    "passage_id",
    "document_id",
    "case_family_id",
    "offset_start",
    "offset_end",
    "passage_text",
    "label",
    "reason",
    "split",
    "verified",
    "replaces",
]


def setup_logging() -> logging.Logger:
    LOG.parent.mkdir(exist_ok=True)
    log = logging.getLogger("rerank_pairs")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in (logging.FileHandler(LOG, mode="w"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
    return log


def row(question: dict, passage: dict, role: str, label: int, reason: str) -> dict:
    return {
        "question_id": question["question_id"],
        "question": question["question"],
        "role": role,
        "passage_id": passage["passage_id"],
        "document_id": passage["document_id"],
        "case_family_id": passage["case_family_id"],
        "offset_start": passage["offset_start"],
        "offset_end": passage["offset_end"],
        "passage_text": passage["text"],
        "label": label,
        "reason": reason,
        "split": question["split"],
        "verified": "",
        "replaces": "",
    }


def families_by_split(questions: list[dict], family_of: dict[str, str]) -> dict[str, set[str]]:
    families: dict[str, set[str]] = {"train": set(), "val": set()}
    for q in questions:
        families[q["split"]] |= {family_of[r["passage_id"]] for r in q["relevant"]}
    assert not families["train"] & families["val"], "a family is in both train and val"
    return families


def documents_in(pool: NegativePool, families: set[str]) -> set[str]:
    return {p["document_id"] for p in pool.passages if p["case_family_id"] in families}


def question_rows(question: dict, pool: NegativePool, by_id: dict, blocked_families: set[str]) -> list[dict]:
    relevant = [by_id[r["passage_id"]] for r in question["relevant"]]
    own_documents = {p["document_id"] for p in relevant}
    # Negatives never come from the question's own document or from families used by the other split.
    excluded = own_documents | documents_in(pool, blocked_families)
    rows = [row(question, p, "relevant", 1, r["reason"]) for p, r in zip(relevant, question["relevant"])]
    for passage, rank, shared in pool.hard_negatives(question, excluded):
        reason = (
            f"BM25 rank {rank} among eligible passages; shares key terms {', '.join(shared)}; "
            f"other document: {passage['title'][:60]}"
        )
        rows.append(row(question, passage, "hard_negative", 0, reason))
    easy = pool.easy_negative(question, excluded)
    rows.append(row(question, easy, "easy_negative", 0, f"random passage sharing no key terms: {easy['title'][:60]}"))
    return rows


def check_counts(questions: list[dict], families: dict[str, set[str]], log: logging.Logger) -> None:
    per_split = {s: sum(q["split"] == s for q in questions) for s in ("train", "val")}
    log.info(f"questions per split: {per_split}; families per split: { {s: len(f) for s, f in families.items()} }")
    assert per_split["train"] >= 10 and len(families["train"]) == 5
    assert per_split["val"] >= 4 and len(families["val"]) == 2


def has_verified_rows() -> bool:
    if not REVIEW.exists():
        return False
    with open(REVIEW, encoding="utf-8", newline="") as file:
        return any(r.get("verified") for r in csv.DictReader(file))


def main() -> None:
    if has_verified_rows() and "--force" not in sys.argv:
        sys.exit(f"{REVIEW.relative_to(ROOT)} already has verified rows; rerun with --force to overwrite them.")
    log = setup_logging()
    eligible = eligible_passages(log)
    pool_passages = [p for passages in eligible.values() for p in passages]
    eligible_ids = {p["passage_id"] for p in pool_passages}
    by_id = passages_by_id()
    questions = load_questions()
    for q in questions:
        missing = [r["passage_id"] for r in q["relevant"] if r["passage_id"] not in eligible_ids]
        assert not missing, f"{q['question_id']} uses excluded passages {missing}"
    family_of = {p["passage_id"]: p["case_family_id"] for p in pool_passages}
    families = families_by_split(questions, family_of)
    check_counts(questions, families, log)
    worst = assert_not_near_public([q["question"] for q in questions])
    log.info(f"max token Jaccard with a public query: {worst:.3f} (< 0.5 required)")

    pool = NegativePool(pool_passages)
    rows = [r for q in questions if q["split"] == "train" for r in question_rows(q, pool, by_id, families["val"])]
    # Validation negatives must also avoid families that training negatives drew from, not just training questions.
    train_row_families = families["train"] | {r["case_family_id"] for r in rows}
    rows += [r for q in questions if q["split"] == "val" for r in question_rows(q, pool, by_id, train_row_families)]
    for i, r in enumerate(rows, start=1):
        r["row_id"] = f"R{i:03d}"
    assert_no_family_leak(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PAIRS, "w", encoding="utf-8") as file:
        for r in rows:
            file.write(json.dumps({k: r[k] for k in FIELDS}) + "\n")
    with open(REVIEW, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({**r, "passage_text": " ".join(r["passage_text"].split())} for r in rows)
    log.info(f"wrote {len(rows)} rows to {PAIRS.relative_to(ROOT)} and {REVIEW.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
