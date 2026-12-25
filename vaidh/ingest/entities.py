import re
from dataclasses import dataclass

import spacy
from spacy.language import Language

SPACY_MODEL = "en_core_web_sm"
SPACY_LABELS = {"PERSON", "ORG"}

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
# \d+ then comma groups of 2 or 3 digits covers both 480,000 and the Indian 4,80,000.
NUMBER = r"\d+(?:,\d{2,3})*(?:\.\d+)?"
SECTION_NUMBER = r"\d+[A-Z]?(?:\(\w+\))*"

RULE_PATTERNS: dict[str, re.Pattern] = {
    "AMOUNT": re.compile(
        rf"\b(?:INR|Rs\.?)\s*{NUMBER}|₹\s*{NUMBER}|(?<![\d,]){NUMBER}\s*रुपये"
    ),
    "DATE": re.compile(
        rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b"
        rf"|\b(?:{MONTHS})\s+\d{{1,2}},\s*\d{{4}}\b"
        r"|\b\d{1,2}/\d{1,2}/\d{4}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
    ),
    "LAW_REF": re.compile(
        rf"\bSections?\s+{SECTION_NUMBER}(?:\s*(?:,|and|or|to)\s*{SECTION_NUMBER})*"
        rf"|\bArticles?\s+{SECTION_NUMBER}"
        r"|\b(?:(?!The\b)[A-Z][a-z]+\s+)+(?:and\s+(?:[A-Z][a-z]+\s+)+)?Act,?\s+\d{4}\b"
    ),
    # Upper-case code with at least one hyphen and one digit: INV-2026-017, A-CEDAR-741.
    "REFERENCE_ID": re.compile(r"\b(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b"),
}

_nlp: Language | None = None


@dataclass
class Entity:
    label: str
    text: str
    document_id: str
    version_id: str
    page: int
    offset_start: int
    offset_end: int
    source: str


Span = tuple[str, int, int, str]


def get_nlp() -> Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(SPACY_MODEL)
    return _nlp


def overlaps(a: Span, b: Span) -> bool:
    return a[1] < b[2] and b[1] < a[2]


def remove_overlaps(spans: list[Span]) -> list[Span]:
    # Earliest start wins; for the same start, the longer match wins.
    kept: list[Span] = []
    for span in sorted(spans, key=lambda s: (s[1], -(s[2] - s[1]))):
        if not any(overlaps(span, other) for other in kept):
            kept.append(span)
    return kept


def rule_spans(text: str) -> list[Span]:
    spans = [
        (label, match.start(), match.end(), "rule")
        for label, pattern in RULE_PATTERNS.items()
        for match in pattern.finditer(text)
    ]
    return remove_overlaps(spans)


def spacy_spans(text: str, rules: list[Span]) -> list[Span]:
    # A span across a line break is spaCy joining a heading to the next line, not a real name.
    spans = [
        (ent.label_, ent.start_char, ent.end_char, "spacy")
        for ent in get_nlp()(text).ents
        if ent.label_ in SPACY_LABELS and "\n" not in ent.text
    ]
    return [span for span in spans if not any(overlaps(span, rule) for rule in rules)]


def extract_entities(page_text: str, document_id: str, version_id: str, page: int, lang: str) -> list[Entity]:
    spans = rule_spans(page_text)
    if lang == "en":
        spans += spacy_spans(page_text, spans)
    entities = [
        Entity(label, page_text[start:end], document_id, version_id, page, start, end, source)
        for label, start, end, source in sorted(spans, key=lambda s: s[1])
    ]
    for entity in entities:
        assert page_text[entity.offset_start:entity.offset_end] == entity.text, entity
    return entities
