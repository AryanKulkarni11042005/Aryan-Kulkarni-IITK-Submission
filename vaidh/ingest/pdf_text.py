from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]

MIN_TEXT_CHARS = 20
HINDI_BAD_START_THRESHOLD = 0.02


def extract_text(path: str, page_number: int) -> str:
    with pymupdf.open(ROOT / path) as doc:
        return doc[page_number - 1].get_text()


def is_devanagari_sign(char: str) -> bool:
    return "ा" <= char <= "्"


def hindi_bad_start_fraction(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    bad_starts = sum(is_devanagari_sign(word[0]) for word in words)
    return bad_starts / len(words)


def ocr_reason(text: str, lang: str) -> str | None:
    if len(text.strip()) < MIN_TEXT_CHARS:
        return "native text empty or too short, likely an image-only page"
    if lang == "hi":
        fraction = hindi_bad_start_fraction(text)
        if fraction > HINDI_BAD_START_THRESHOLD:
            return (
                f"native Hindi text has {fraction:.3f} of words starting with a vowel sign "
                f"(threshold {HINDI_BAD_START_THRESHOLD})"
            )
    return None
