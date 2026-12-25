import json
import re

from vaidh.core.access import NOT_AVAILABLE, read_matter_artifact
from vaidh.ingest.entities import rule_spans

NOT_STATED = "not stated"
SECTIONS = {
    "key_statements": ("FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION"),
    "decisions": ("DECISION",),
    "required_documents": ("DOCUMENT_STATUS",),
    "pending_actions": ("ACTION_ITEM",),
    "risks": ("RISK",),
    "dates": ("SCHEDULED_EVENT", "DEADLINE"),
    "open_questions": ("OPEN_QUESTION",),
    "recommendations": ("RECOMMENDATION",),
}
TRACKED = ("decisions", "pending_actions", "dates")
SELF_COMMITMENT = re.compile(r"\bI(?: will|'ll|’ll)\b")
CANCEL = re.compile(r"\b(?:cancel\w*|no longer|scrap\w*|drop\w*)\b", re.IGNORECASE)
REVISE = re.compile(r"\b(?:instead|revised?)\b", re.IGNORECASE)
SPEAKERS_LINE = re.compile(r"\bSpeakers:\s*(?P<names>[^\n]+)")
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "for",
    "we",
    "i",
    "will",
    "that",
    "this",
    "it",
    "is",
    "be",
    "in",
    "on",
    "by",
    "any",
    "our",
    "not",
    "with",
    "us",
    "please",
    "instead",
    "no",
    "longer",
}


def load_meeting(matter_id: str) -> dict | None:
    # Read only from this client's own folder; another client's meeting is never visible.
    spans = read_matter_artifact(matter_id, matter_id, "meeting_spans.jsonl")
    predictions = read_matter_artifact(matter_id, matter_id, "meeting_predictions.jsonl")
    transcript = read_matter_artifact(matter_id, matter_id, "meeting_transcript.txt")
    if not (spans and predictions and transcript):
        return None
    predicted = {p["span_id"]: p for p in map(json.loads, predictions.splitlines())}
    rows = [
        {**s, "predicted": predicted[s["span_id"]]["predicted"], "confidence": predicted[s["span_id"]]["confidence"]}
        for s in map(json.loads, spans.splitlines())
    ]
    return {"spans": rows, "transcript": transcript, "speakers": speaker_names(transcript)}


def speaker_names(transcript: str) -> list[str]:
    match = SPEAKERS_LINE.search(transcript)
    if not match:
        return []
    return [re.sub(r"\s*\(.*?\)", "", name).strip(" .") for name in match.group("names").split(",")]


def owner(span: dict, speakers: list[str]) -> str:
    if SELF_COMMITMENT.search(span["text"]):
        return span["speaker"]
    # A named owner is someone addressed ("Arjun, please …") or said to act ("Arjun will …").
    for name in speakers:
        if re.search(rf"^{name},|\b{name} (?:will|to)\b", span["text"]):
            return name
    return NOT_STATED


def dates_in(text: str) -> list[str]:
    return [text[s:e] for kind, s, e, _ in rule_spans(text) if kind == "DATE"]


def deadline(span: dict, next_span: dict | None) -> str:
    own = dates_in(span["text"])
    if own:
        return own[0]
    linked = next_span and next_span["predicted"] == "DEADLINE" and next_span["turn_id"] == span["turn_id"]
    if linked and dates_in(next_span["text"]):
        return f"{dates_in(next_span['text'])[0]} (from {next_span['span_id']})"
    return NOT_STATED


def item(span: dict) -> dict:
    return {
        "text": span["text"],
        "span_id": span["span_id"],
        "turn_id": span["turn_id"],
        "speaker": span["speaker"],
        "offset_start": span["offset_start"],
        "offset_end": span["offset_end"],
        "predicted_role": span["predicted"],
        "confidence": span["confidence"],
        "status": "open",
    }


def key_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def apply_changes(minutes: dict, spans: list[dict]) -> None:
    for later in spans:
        change = "cancelled" if CANCEL.search(later["text"]) else "superseded" if REVISE.search(later["text"]) else None
        if not change:
            continue
        for section in TRACKED:
            for entry in minutes[section]:
                earlier = entry["span_id"] < later["span_id"] and entry["status"] == "open"
                if earlier and len(key_words(entry["text"]) & key_words(later["text"])) >= 2:
                    entry["status"] = change
                    entry["replaced_by"] = {
                        "span_id": later["span_id"],
                        "turn_id": later["turn_id"],
                        "text": later["text"],
                    }


def build_minutes(meeting: dict) -> dict:
    spans, speakers = meeting["spans"], meeting["speakers"]
    minutes: dict = {section: [] for section in SECTIONS}
    for i, span in enumerate(spans):
        section = next((name for name, roles in SECTIONS.items() if span["predicted"] in roles), None)
        if section is None:
            continue
        entry = item(span)
        if section == "pending_actions":
            entry["owner"] = owner(span, speakers)
            entry["deadline"] = deadline(span, spans[i + 1] if i + 1 < len(spans) else None)
        if section == "dates":
            entry["date"] = (dates_in(span["text"]) or [NOT_STATED])[0]
        minutes[section].append(entry)
    apply_changes(minutes, spans)
    return minutes


def minutes_for(matter_id: str) -> dict | str:
    meeting = load_meeting(matter_id)
    return build_minutes(meeting) if meeting else NOT_AVAILABLE
