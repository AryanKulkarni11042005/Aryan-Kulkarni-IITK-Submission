import json

from vaidh.ingest.pdf_text import ROOT

ARTIFACTS = ROOT / "artifacts"
PASSAGES = ARTIFACTS / "passages.jsonl"
CORPUS = ROOT / "data" / "clean_corpus" / "documents.jsonl"

_passages: list[dict] | None = None
_by_id: dict[str, dict] | None = None
_documents: dict[str, dict] | None = None


def corpus_documents() -> dict[str, dict]:
    global _documents
    if _documents is None:
        with open(CORPUS, encoding="utf-8") as file:
            records = [json.loads(line) for line in file if line.strip()]
        _documents = {record["document_id"]: record for record in records}
    return _documents


def load_passages() -> list[dict]:
    global _passages
    if _passages is None:
        with open(PASSAGES, encoding="utf-8") as file:
            _passages = [json.loads(line) for line in file if line.strip()]
    return _passages


def passages_by_id() -> dict[str, dict]:
    global _by_id
    if _by_id is None:
        _by_id = {passage["passage_id"]: passage for passage in load_passages()}
    return _by_id
