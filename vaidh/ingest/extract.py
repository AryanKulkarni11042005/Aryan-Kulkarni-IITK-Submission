from dataclasses import dataclass
from vaidh.ingest.pdf_text import (
    HINDI_BAD_START_THRESHOLD,
    MIN_TEXT_CHARS,
    extract_text,
    hindi_bad_start_fraction,
    looks_corrupted,
)
from vaidh.ingest.ocr import ocr_page





TESSERACT_LANGS = {"en": "eng", "hi": "hin+eng"}


### Method can be native (pymupdf), ocr, or failed (neither produced text)
@dataclass
class PageText:
    path: str
    page_number: int
    text: str
    method: str
    reason: str


def fallback_reason(text: str, lang: str) -> str:
    if len(text.strip()) < MIN_TEXT_CHARS:
        return "native text empty or too short, likely an image-only page"
    fraction = hindi_bad_start_fraction(text)
    return (
        f"native Hindi text has {fraction:.3f} of words starting with a vowel sign "
        f"(threshold {HINDI_BAD_START_THRESHOLD})"
    )


def read_page(path: str, page_number: int, lang: str) -> PageText:
    native = extract_text(path, page_number)
    if not looks_corrupted(native, lang):
        return PageText(path, page_number, native, "native", "native text passed checks")

    reason = fallback_reason(native, lang)
    text = ocr_page(path, page_number, lang=TESSERACT_LANGS[lang])
    if not text.strip():
        return PageText(path, page_number, "", "failed", f"{reason}; OCR also returned no text")
    return PageText(path, page_number, text, "ocr", reason)


if __name__ == "__main__":
    samples = [
        ("data/raw_pdfs/statute-contract_source_en.pdf", 31, "en"),
        ("data/raw_pdfs/statute_contract_source_hi.pdf", 2, "hi"),
        ("data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "en"),
        ("data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, "hi"),
        ("data/matters/matter-a/petition.pdf", 1, "en"),
    ]
    for path, page_number, lang in samples:
        page = read_page(path, page_number, lang)
        print(f"{path} p{page_number}: {page.method} ({page.reason})")
        print(page.text[:80].replace("\n", " "))
