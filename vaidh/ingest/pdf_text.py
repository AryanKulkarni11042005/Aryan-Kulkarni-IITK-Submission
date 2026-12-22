import pymupdf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MIN_TEXT_CHARS = 20
HINDI_BAD_START_THRESHOLD = 0.02


def extract_text(path: str, page_number: int) -> str:
    text = ""
    with pymupdf.open(ROOT / path) as doc:
        text = doc[page_number-1].get_text()
    return text


def is_devanagari_sign(char: str) -> bool:
    return "ा" <= char <= "्"


def hindi_bad_start_fraction(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    bad_starts = sum(is_devanagari_sign(word[0]) for word in words)
    return bad_starts / len(words)


def looks_corrupted(text: str, lang: str) -> bool:
    if len(text.strip()) < MIN_TEXT_CHARS:
        return True
    if lang == "hi":
        return hindi_bad_start_fraction(text) > HINDI_BAD_START_THRESHOLD
    return False


if __name__ == "__main__":
    # Imported here because ocr.py imports ROOT from this module.
    from vaidh.ingest.ocr import ocr_page

    text_en = extract_text("data/raw_pdfs/statute-contract_source_en.pdf", 31)
    text_hin = extract_text("data/raw_pdfs/statute_contract_source_hi.pdf", 2)
    print(text_en[:100])
    print(text_hin[:100])

    ocr_hin = ocr_page("data/raw_pdfs/statute_contract_source_hi.pdf", 2, lang="hin+eng")
    print("native bad-start fraction:", hindi_bad_start_fraction(text_hin))
    print("ocr bad-start fraction:", hindi_bad_start_fraction(ocr_hin))
    print("native looks corrupted:", looks_corrupted(text_hin, "hi"))
    print("ocr looks corrupted:", looks_corrupted(ocr_hin, "hi"))
