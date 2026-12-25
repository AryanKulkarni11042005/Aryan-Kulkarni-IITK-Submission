import re
from dataclasses import asdict

from vaidh.core.access import visible_versions
from vaidh.core.registry import Citation, DocumentVersion, Registry
from vaidh.ingest.entities import rule_spans
from vaidh.ingest.pdf_text import extract_text
from vaidh.search.petition import sentence_spans

PAGE = 1
PARTY_NOTE = "party assertion, not a finding"
MISSING = "missing"
NOT_STATED = "not stated"
# Title words decide which side of the dispute a document speaks for.
ROLES = {"PETITION": "Petitioner", "NOTE": "Client note", "RESPONSE": "Respondent"}
PAYMENT = re.compile(r"\b(?:paid|received|payment)\b", re.IGNORECASE)
PAYMENT_EVENT = re.compile(r"\b(?:paid|received)\b", re.IGNORECASE)
# Partial cues first: "not been fully paid" also contains "fully".
PARTIAL = re.compile(r"\b(?:only|partial(?:ly)?|balance|not been fully paid)\b", re.IGNORECASE)
FULL = re.compile(r"\b(?:fully|in full|entire(?:ly)?)\b", re.IGNORECASE)
NON_PAYMENT_DATE = re.compile(r"\b(?:due|issued|dated|signed|invoice)\b[^.]*$", re.IGNORECASE)


def role(version: DocumentVersion) -> str | None:
    return next((name for word, name in ROLES.items() if word in version.title.upper()), None)


def active_party_documents(registry: Registry, matter_id: str) -> list[DocumentVersion]:
    versions = [
        v
        for v in visible_versions(registry, matter_id)
        if v.owner == matter_id and registry.active_version(v.document_id) == v.version_id and role(v)
    ]
    return sorted(versions, key=lambda v: list(ROLES.values()).index(role(v)))


def payment_sentences(text: str) -> list[tuple[int, int]]:
    return [(s, e) for s, e in sentence_spans(text) if PAYMENT.search(text[s:e])]


def spans_inside(text: str, label: str, start: int, end: int) -> list[tuple[int, int]]:
    return [(s, e) for kind, s, e, _ in rule_spans(text) if kind == label and start <= s and e <= end]


def field_value(value: str, version: DocumentVersion, span: tuple[int, int] | None, speaker: str) -> dict:
    citation = asdict(Citation(version.document_id, version.version_id, PAGE, *span)) if span else None
    return {"value": value, "citation": citation, "speaker": speaker, "note": PARTY_NOTE}


def payment_status(text: str, sentences: list[tuple[int, int]]) -> tuple[str, tuple[int, int] | None]:
    for start, end in sentences:
        if PARTIAL.search(text[start:end]):
            return "partially paid", (start, end)
        if FULL.search(text[start:end]):
            return "fully paid", (start, end)
    return NOT_STATED, None


def payment_amount_and_date(text: str, sentences: list[tuple[int, int]]) -> tuple[tuple | None, tuple | None]:
    for start, end in sentences:
        amounts = spans_inside(text, "AMOUNT", start, end)
        if PAYMENT_EVENT.search(text[start:end]) and amounts:
            dates = [
                d for d in spans_inside(text, "DATE", start, end) if not NON_PAYMENT_DATE.search(text[start : d[0]])
            ]
            return amounts[0], (dates[0] if dates else None)
    return None, None


def compare_document(version: DocumentVersion) -> dict:
    text = extract_text(version.path, PAGE)
    speaker = role(version)
    sentences = payment_sentences(text)
    status, status_span = payment_status(text, sentences)
    amount, date = payment_amount_and_date(text, sentences)
    return {
        "document_id": version.document_id,
        "version_id": version.version_id,
        "speaker": speaker,
        "payment_sentences": [
            {"text": text[s:e], "page": PAGE, "offset_start": s, "offset_end": e} for s, e in sentences
        ],
        "status": field_value(status, version, status_span, speaker),
        "amount": field_value(text[slice(*amount)] if amount else MISSING, version, amount, speaker),
        "payment_date": field_value(text[slice(*date)] if date else MISSING, version, date, speaker),
    }


def comparable(field: str, value: str) -> str:
    return re.sub(r"\D", "", value) if field == "amount" and value != MISSING else value


def disagreements(documents: list[dict]) -> list[str]:
    fields = ("status", "amount", "payment_date")
    return [f for f in fields if len({comparable(f, d[f]["value"]) for d in documents}) > 1]


def compare_matter(registry: Registry, matter_id: str) -> dict:
    documents = [compare_document(v) for v in active_party_documents(registry, matter_id)]
    return {"matter_id": matter_id, "documents": documents, "disagreements": disagreements(documents)}
