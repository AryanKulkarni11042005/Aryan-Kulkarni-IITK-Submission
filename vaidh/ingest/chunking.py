import re

TARGET_WORDS = 200
MAX_WORDS = 300
MIN_WORDS = 20

BLANK_LINES = re.compile(r"\n[ \t]*\n\s*")
# Split after the punctuation and its space, so each sentence keeps its own full stop.
SENTENCE_END = re.compile(r"(?<=[.?!]) (?=[A-Z0-9])")
CLAUSE_BREAK = re.compile(r"(?<=;) |\n")
WORD = re.compile(r"\S+")

Span = tuple[int, int]


def word_count(text: str) -> int:
    return len(text.split())


def span_words(text: str, span: Span) -> int:
    return word_count(text[span[0]:span[1]])


def strip_span(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def split_spans(text: str, start: int, end: int, separator: re.Pattern) -> list[Span]:
    spans = []
    for match in separator.finditer(text, start, end):
        spans.append(strip_span(text, start, match.start()))
        start = match.end()
    spans.append(strip_span(text, start, end))
    return [span for span in spans if span]


def cut_words(text: str, start: int, end: int) -> list[Span]:
    words = [match.span() for match in WORD.finditer(text, start, end)]
    return [
        (words[i][0], words[min(i + TARGET_WORDS, len(words)) - 1][1])
        for i in range(0, len(words), TARGET_WORDS)
    ]


def split_long(text: str, span: Span) -> list[Span]:
    if span_words(text, span) <= MAX_WORDS:
        return [span]
    pieces = []
    for clause in split_spans(text, *span, CLAUSE_BREAK):
        if span_words(text, clause) > MAX_WORDS:
            pieces.extend(cut_words(text, *clause))
        else:
            pieces.append(clause)
    return pieces


def sentence_units(text: str, span: Span) -> list[Span]:
    units = []
    for sentence in split_spans(text, *span, SENTENCE_END):
        units.extend(split_long(text, sentence))
    return units


def paragraph_units(text: str, start: int, end: int) -> list[Span]:
    units = []
    for paragraph in split_spans(text, start, end, BLANK_LINES):
        if span_words(text, paragraph) <= MAX_WORDS:
            units.append(paragraph)
        else:
            units.extend(sentence_units(text, paragraph))
    return units


def rebalance(text: str, span: Span) -> list[Span]:
    units = []
    for paragraph in split_spans(text, *span, BLANK_LINES):
        units.extend(sentence_units(text, paragraph))
    return pack_units(text, units)


def pack_units(text: str, units: list[Span]) -> list[Span]:
    packed: list[Span] = []
    current_start, current_end, current_words = None, None, 0
    for start, end in units:
        words = span_words(text, (start, end))
        if current_start is not None and current_words + words > TARGET_WORDS:
            packed.append((current_start, current_end))
            current_start, current_words = None, 0
        if current_start is None:
            current_start = start
        current_end = end
        current_words += words
    if current_start is not None:
        packed.append((current_start, current_end))
    return packed


def merge_tiny(text: str, spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for span in spans:
        tiny_here = span_words(text, span) < MIN_WORDS
        tiny_before = bool(merged) and span_words(text, merged[-1]) < MIN_WORDS
        if not merged or not (tiny_here or tiny_before):
            merged.append(span)
            continue
        joined = (merged[-1][0], span[1])
        if span_words(text, joined) <= MAX_WORDS:
            merged[-1] = joined
        else:
            # The neighbour is one near-MAX paragraph; re-splitting at sentences keeps both limits.
            merged[-1:] = rebalance(text, joined)
    return merged


def page_regions(document: dict) -> list[tuple[int, int, int | None]]:
    if document["document_type"] == "statutory_extract":
        return [(e["offset_start"], e["offset_end"], e["page"]) for e in document["page_map"]]
    return [(0, len(document["text"]), None)]


def passage_record(document: dict, index: int, span: Span, page: int | None) -> dict:
    start, end = span
    text = document["text"][start:end]
    return {
        "passage_id": f"{document['document_id']}::{index:04d}",
        "document_id": document["document_id"],
        "case_family_id": document["case_family_id"],
        "document_type": document["document_type"],
        "title": document["title"],
        "court": document["court"],
        "decision_date": document["decision_date"],
        "text_sha256": document["text_sha256"],
        "offset_start": start,
        "offset_end": end,
        "text": text,
        "word_count": word_count(text),
        "pdf_page": page,
        "original_pdf": document.get("original_pdf") if page is not None else None,
    }


def build_passages(document: dict) -> list[dict]:
    text = document["text"]
    spans_with_pages = []
    for start, end, page in page_regions(document):
        packed = pack_units(text, paragraph_units(text, start, end))
        spans_with_pages.extend((span, page) for span in merge_tiny(text, packed))
    return [
        passage_record(document, index, span, page)
        for index, (span, page) in enumerate(spans_with_pages)
    ]
