import json
from collections import Counter
from statistics import median

from vaidh.ingest.chunking import MAX_WORDS, MIN_WORDS, build_passages
from vaidh.ingest.pdf_text import ROOT

CORPUS = ROOT / "data" / "clean_corpus" / "documents.jsonl"
OUTPUT = ROOT / "artifacts" / "passages.jsonl"
EXPECTED_RECORDS = 244


def load_documents() -> list[dict]:
    with open(CORPUS, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def within_page(passage: dict, page_map: list[dict]) -> bool:
    return any(
        entry["page"] == passage["pdf_page"]
        and entry["offset_start"] <= passage["offset_start"]
        and passage["offset_end"] <= entry["offset_end"]
        for entry in page_map
    )


def check_passages(documents: list[dict], passages: list[dict]) -> None:
    by_id = {document["document_id"]: document for document in documents}
    # Judgments have pdf_page None, so this counts passages per document for them.
    per_page = Counter((p["document_id"], p["pdf_page"]) for p in passages)
    for passage in passages:
        document = by_id[passage["document_id"]]
        passage_id = passage["passage_id"]
        assert document["text"][passage["offset_start"] : passage["offset_end"]] == passage["text"], passage_id
        assert passage["word_count"] <= MAX_WORDS, passage_id
        is_alone = per_page[(passage["document_id"], passage["pdf_page"])] == 1
        assert passage["word_count"] >= MIN_WORDS or is_alone, passage_id
        if passage["document_type"] == "statutory_extract":
            assert within_page(passage, document["page_map"]), passage_id
    covered = {passage["document_id"] for passage in passages}
    assert covered == set(by_id) and len(covered) == EXPECTED_RECORDS, len(covered)


def write_passages(passages: list[dict]) -> None:
    OUTPUT.parent.mkdir(exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as file:
        for passage in passages:
            file.write(json.dumps(passage, ensure_ascii=False) + "\n")


def print_summary(documents: list[dict], passages: list[dict]) -> None:
    sizes = [passage["word_count"] for passage in passages]
    print(f"records covered:  {len({p['document_id'] for p in passages})}")
    print(f"words covered:    {sum(document['word_count'] for document in documents)}")
    print(f"passage words:    {sum(sizes)}")
    print(f"passages:         {len(passages)}")
    print(f"passage words min/median/max: {min(sizes)} / {median(sizes)} / {max(sizes)}")
    for document_type, count in Counter(p["document_type"] for p in passages).items():
        print(f"  {document_type}: {count}")
    statute_pages = Counter(
        (p["document_id"], p["pdf_page"]) for p in passages if p["document_type"] == "statutory_extract"
    )
    print("statute passages per pdf_page:")
    for (document_id, page), count in sorted(statute_pages.items()):
        print(f"  {document_id} p{page}: {count}")


def main() -> None:
    documents = load_documents()
    passages = [passage for document in documents for passage in build_passages(document)]
    check_passages(documents, passages)
    write_passages(passages)
    print_summary(documents, passages)
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
