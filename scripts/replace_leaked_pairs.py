import csv
import json
import logging

from scripts.build_rerank_pairs import FIELDS, LOG, PAIRS, REVIEW, documents_in, row
from scripts.rerank_exclusions import eligible_passages
from vaidh.ingest.pdf_text import ROOT
from vaidh.rerank.training_data import (
    NegativePool,
    active_rows,
    assert_no_family_leak,
    leaked_rows,
    load_questions,
)


def setup_logging() -> logging.Logger:
    log = logging.getLogger("replace_leaked_pairs")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in (logging.FileHandler(LOG, mode="a"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
    return log


def read_review() -> list[dict]:
    with open(REVIEW, encoding="utf-8", newline="") as file:
        return [{"replaces": "", **r} for r in csv.DictReader(file)]


def replacement(leaked: dict, rows: list[dict], question: dict, pool: NegativePool) -> dict:
    train_families = {r["case_family_id"] for r in rows if r["split"] == "train"}
    siblings = {r["document_id"] for r in rows if r["question_id"] == leaked["question_id"]}
    excluded = siblings | documents_in(pool, train_families)
    if leaked["role"] == "hard_negative":
        passage, rank, shared = pool.hard_negatives(question, excluded, count=1)[0]
        reason = (
            f"BM25 rank {rank} among eligible passages; shares key terms {', '.join(shared)}; "
            f"other document: {passage['title'][:60]}"
        )
    else:
        passage = pool.easy_negative(question, excluded)
        reason = f"random passage sharing no key terms: {passage['title'][:60]}"
    new = row(question, passage, leaked["role"], 0, f"{reason}; replaces {leaked['row_id']} (family also in training)")
    return {**new, "replaces": leaked["row_id"]}


def write_review(rows: list[dict]) -> None:
    with open(REVIEW, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    log = setup_logging()
    rows = read_review()
    leaks = leaked_rows(active_rows(rows))
    if not leaks:
        log.info("no validation row shares a family with a training row; nothing to replace")
        return

    pool = NegativePool([p for passages in eligible_passages(log).values() for p in passages])
    questions = {q["question_id"]: q for q in load_questions()}
    added = []
    for leaked in leaks:
        new = replacement(leaked, active_rows(rows) + added, questions[leaked["question_id"]], pool)
        new["row_id"] = f"R{len(rows) + len(added) + 1:03d}"
        log.info(
            f"{new['row_id']} replaces {leaked['row_id']} ({leaked['case_family_id']}): "
            f"{new['passage_id']} {new['case_family_id']}"
        )
        added.append(new)

    rows += [{**r, "passage_text": " ".join(r["passage_text"].split())} for r in added]
    assert_no_family_leak(active_rows(rows))
    write_review(rows)
    with open(PAIRS, "a", encoding="utf-8") as file:
        for r in added:
            file.write(json.dumps({k: r[k] for k in FIELDS}) + "\n")
    log.info(f"appended {len(added)} rows to {REVIEW.relative_to(ROOT)} and {PAIRS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
