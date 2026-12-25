import json
import re

from rank_bm25 import BM25Okapi

from vaidh.core.access import visible_versions
from vaidh.core.registry import Registry
from vaidh.ingest.entities import rule_spans
from vaidh.ingest.extract import read_page
from vaidh.review.compare import PAYMENT
from vaidh.search.hybrid import search
from vaidh.search.petition import sentence_spans
from vaidh.search.sparse import tokenize

CLIENT_SENTENCES = 4
LIBRARY_PASSAGES = 3
PARTY_NOTE = "party assertion from a client document, not a court finding"
# A-CEDAR-741 is the pack's wrong-folder test string; B-LOTUS-963 is B's internal reference, also B-only.
CANARIES = {"matter-a": "A-CEDAR-741", "matter-b": "B-LOTUS-963"}


def client_pages(registry: Registry, matter_id: str) -> list[dict]:
    pages = []
    for version in visible_versions(registry, matter_id):
        # Only this client's own active documents; shared library documents are searched separately.
        if version.owner != matter_id or registry.active_version(version.document_id) != version.version_id:
            continue
        page = read_page(version.path, 1, version.language if version.language in ("en", "hi") else "en")
        pages.append(
            {
                "document_id": version.document_id,
                "version_id": version.version_id,
                "title": version.title,
                "page": 1,
                "text": page.text,
                "method": page.method,
                "reason": page.reason,
            }
        )
    return pages


VALUE_TYPES = ("AMOUNT", "DATE", "REFERENCE_ID")
PAYMENT_STATE = re.compile(r"\b(?:paid|unpaid|received|remains|outstanding|settled)\b", re.IGNORECASE)


def sentence_values(sentence: str) -> list[dict]:
    return [
        {"type": kind, "text": sentence[start:end]}
        for kind, start, end, _ in rule_spans(sentence)
        if kind in VALUE_TYPES
    ]


def page_sentences(page: dict) -> list[dict]:
    sentences = []
    for s, e in sentence_spans(page["text"]):
        text = " ".join(page["text"][s:e].split())
        sentences.append(
            {
                "document_id": page["document_id"],
                "version_id": page["version_id"],
                "title": page["title"],
                "page": page["page"],
                "offset_start": s,
                "offset_end": e,
                "text": text,
                "values": sentence_values(text),
            }
        )
    return sentences


def references_in(text: str) -> set[str]:
    return {v["text"] for v in sentence_values(text) if v["type"] == "REFERENCE_ID"}


def status_sentences(question: str, pages: list[dict]) -> list[dict]:
    # A status question about a named invoice: the payment statements of documents that name it.
    wanted = references_in(question)
    about = [p for p in pages if wanted and wanted & references_in(" ".join(p["text"].split()))]
    return [
        {**s, "note": PARTY_NOTE}
        for p in about
        for s in page_sentences(p)
        if PAYMENT.search(s["text"]) or PAYMENT_STATE.search(s["text"])
    ]


def rank_sentences(question: str, sentences: list[dict]) -> list[dict]:
    if not sentences:
        return []
    scores = BM25Okapi([tokenize(s["text"]) for s in sentences]).get_scores(tokenize(question))
    ranked = sorted(zip(sentences, scores), key=lambda item: -item[1])
    return [
        {**s, "score": round(float(score), 3), "note": PARTY_NOTE}
        for s, score in ranked[:CLIENT_SENTENCES]
        if score > 0
    ]


def client_file_search(registry: Registry, matter_id: str, question: str) -> dict:
    pages = client_pages(registry, matter_id)
    sentences = [s for page in pages for s in page_sentences(page)]
    library = search("hybrid", question, {}, LIBRARY_PASSAGES)
    return {
        "matter_id": matter_id,
        "question": question,
        "client_documents": [{k: p[k] for k in ("document_id", "version_id", "title", "method")} for p in pages],
        "status_statements": status_sentences(question, pages),
        "client_sentences": rank_sentences(question, sentences),
        "library": [
            {"passage_id": r["passage_id"], "title": r["title"], "text": " ".join(r["text"].split())[:400]}
            for r in library
        ],
    }


def output_text(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def matter_sentences(registry: Registry, matter_id: str) -> set[str]:
    return {s["text"] for page in client_pages(registry, matter_id) for s in page_sentences(page)}


def scope_check(registry: Registry, result: dict, other_matter: str) -> dict:
    text = output_text(result)
    # Boilerplate shared word for word by both clients' files (the synthetic-document banner) is not a leak.
    own = matter_sentences(registry, result["matter_id"])
    leaked = sorted(s for s in matter_sentences(registry, other_matter) - own if s in text)
    canary = CANARIES[other_matter]
    return {
        "matter_id": result["matter_id"],
        "other_matter": other_matter,
        "canary": canary,
        "canary_absent": canary not in text,
        "other_matter_sentences_found": leaked,
        "passed": canary not in text and not leaked,
    }
