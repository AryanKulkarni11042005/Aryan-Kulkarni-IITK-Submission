import re

import numpy as np

from vaidh.review.nli import THRESHOLD, nli_scores
from vaidh.search.dense import QUERY_PREFIX, get_model
from vaidh.search.sentence_vectors import passage_sha256, stored_vector

SENTENCE_BREAK = re.compile(r"(?<=[.?!;])\s+")
MIN_SENTENCE_WORDS = 6
MIN_SCORE = 0.6
MIN_SENTENCES, MAX_SENTENCES = 3, 5
MAX_LIMITING = 5
# Switched off only by scripts/measure_perf.py to time the old per-query embedding path.
USE_STORED_VECTORS = True
# Two per passage at most, so one long judgment can't fill the whole answer.
MAX_PER_PASSAGE = 2
NO_ANSWER = "The retrieved sources do not answer this question."
QUOTED_NOTE = "quoted in judgment, not the court's own words"
DIRECTION_NOTE = "Direction is an NLI model judgment against the client's position; read each sentence in context."
SUPPORTS, AGAINST, UNCLEAR = "supports client", "against client", "unclear – read in context"

LIMITING_CUES = {
    "no dues": re.compile(r"\bno[\s-]+dues\b"),
    "full and final": re.compile(r"\bfull and final\b"),
    "accord and satisfaction": re.compile(r"\baccord and satisfaction\b"),
    "discharge": re.compile(r"\bdischarg\w*"),
    "bar": re.compile(r"\bbar(?:s|red)?\b"),
    "not entitled": re.compile(r"\bnot entitled\b"),
    "cannot": re.compile(r"\bcannot\b"),
}
QUOTED_OPENERS = ("your client", "my client", "we hereby", "dear sir")
QUOTE_MARKER = re.compile(r"\bquote\b", re.IGNORECASE)
UNQUOTE_MARKER = re.compile(r"\bunquote\b", re.IGNORECASE)


def limiting_cues(sentence: str) -> list[str]:
    text = sentence.lower().replace("'", " ").replace("‘", " ").replace("’", " ")
    return [cue for cue, pattern in LIMITING_CUES.items() if pattern.search(text)]


def last_position(pattern: re.Pattern, text: str) -> int:
    positions = [m.start() for m in pattern.finditer(text)]
    return positions[-1] if positions else -1


def is_opening_quote(text: str, i: int) -> bool:
    if text[i] == "“":
        return True
    if text[i] == "”":
        return False
    after = text[i + 1 : i + 2]
    before = text[i - 1 : i] if i > 0 else " "
    return bool(after) and not after.isspace() and (before.isspace() or before in "(:[—-")


def nearest_quote(text: str, positions: range) -> int | None:
    return next((i for i in positions if text[i] in '"“”'), None)


def inside_quotation(text: str, start: int, end: int) -> bool:
    # Checking the nearest quote on each side also catches a quotation opened in the previous passage.
    before = nearest_quote(text, range(start - 1, -1, -1))
    if before is not None:
        return is_opening_quote(text, before)
    after = nearest_quote(text, range(end, len(text)))
    return after is not None and not is_opening_quote(text, after)


def is_quoted(passage_text: str, local_start: int, sentence: str) -> bool:
    before = passage_text[:local_start]
    inside_markers = last_position(QUOTE_MARKER, before) > last_position(UNQUOTE_MARKER, before)
    starts_quoted = sentence[:1] in "\"“'‘" or sentence.lower().startswith(QUOTED_OPENERS)
    local_end = local_start + len(sentence)
    return inside_quotation(passage_text, local_start, local_end) or inside_markers or starts_quoted


def passage_sentences(result: dict) -> list[dict]:
    text, base = result["text"], result["offset_start"]
    text_sha = passage_sha256(text)
    sentences, start = [], 0
    for match in [*SENTENCE_BREAK.finditer(text), None]:
        end = match.start() if match else len(text)
        piece = text[start:end].strip()
        if len(piece.split()) >= MIN_SENTENCE_WORDS:
            local = text.index(piece, start)
            sentences.append(
                {
                    "text": piece,
                    "passage_id": result["passage_id"],
                    "document_id": result["document_id"],
                    "title": result["title"],
                    "offset_start": base + local,
                    "offset_end": base + local + len(piece),
                    "quoted": is_quoted(text, local, piece),
                    "limiting_cues": limiting_cues(piece),
                    "passage_sha256": text_sha,
                }
            )
        start = match.end() if match else len(text)
    return sentences


def sentence_vectors(sentences: list[dict]) -> np.ndarray:
    stored = [stored_vector(s) if USE_STORED_VECTORS else None for s in sentences]
    missing = [i for i, vector in enumerate(stored) if vector is None]
    if missing:
        encoded = get_model().encode([sentences[i]["text"] for i in missing], normalize_embeddings=True, batch_size=64)
        for i, vector in zip(missing, encoded):
            stored[i] = vector
    return np.vstack(stored)


def score_sentences(question: str, sentences: list[dict]) -> np.ndarray:
    query = get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    return sentence_vectors(sentences) @ query


def with_score(sentence: dict, score: float) -> dict:
    return {**sentence, "score": round(float(score), 4)}


def select_supporting(sentences: list[dict], scores: np.ndarray) -> list[dict]:
    chosen: list[dict] = []
    per_passage: dict[str, int] = {}
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < MIN_SCORE or len(chosen) == MAX_SENTENCES:
            break
        passage_id = sentences[i]["passage_id"]
        if per_passage.get(passage_id, 0) < MAX_PER_PASSAGE:
            per_passage[passage_id] = per_passage.get(passage_id, 0) + 1
            chosen.append(with_score(sentences[i], scores[i]))
    return chosen


def select_limiting(sentences: list[dict], scores: np.ndarray, supporting: list[dict]) -> list[dict]:
    supporting_index = {(s["document_id"], s["offset_start"]): n for n, s in enumerate(supporting, start=1)}
    limiting = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < MIN_SCORE or len(limiting) == MAX_LIMITING:
            break
        if sentences[i]["limiting_cues"]:
            key = (sentences[i]["document_id"], sentences[i]["offset_start"])
            limiting.append({**with_score(sentences[i], scores[i]), "supporting_index": supporting_index.get(key)})
    return limiting


def direction(scores: dict[str, float]) -> str:
    if scores["entailment"] >= THRESHOLD:
        return SUPPORTS
    if scores["contradiction"] >= THRESHOLD:
        return AGAINST
    return UNCLEAR


def label_directions(limiting: list[dict], client_position: str | None) -> list[dict]:
    if not client_position:
        return [{**s, "direction": None, "nli": None} for s in limiting]
    scores = nli_scores([(" ".join(s["text"].split()), client_position) for s in limiting])
    return [{**s, "direction": direction(score), "nli": score} for s, score in zip(limiting, scores)]


def citation(n: int, sentence: dict) -> str:
    return f"[{n}, {QUOTED_NOTE}]" if sentence["quoted"] else f"[{n}]"


def answer_text(chosen: list[dict]) -> str:
    return " ".join(f"{s['text']} {citation(n, s)}" for n, s in enumerate(chosen, start=1))


def answer_question(question: str, results: list[dict], client_position: str | None = None) -> dict:
    sentences = [s for result in results for s in passage_sentences(result)]
    scores = score_sentences(question, sentences) if sentences else np.array([])
    supporting = select_supporting(sentences, scores) if sentences else []
    limiting = select_limiting(sentences, scores, supporting) if sentences else []
    limiting = label_directions(limiting, client_position)
    if not supporting:
        return {"status": "no_answer", "text": NO_ANSWER, "sentences": [], "limiting": limiting, "note": NO_ANSWER}
    status = "answered" if len(supporting) >= MIN_SENTENCES else "limited"
    note = (
        "Quoted source sentences, not legal advice or a finding about this matter."
        if status == "answered"
        else f"Only {len(supporting)} source sentence(s) passed the relevance threshold {MIN_SCORE}; "
        "evidence is limited."
    )
    return {
        "status": status,
        "text": answer_text(supporting),
        "sentences": supporting,
        "limiting": limiting,
        "note": note,
    }
