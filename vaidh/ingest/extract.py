from dataclasses import dataclass

import pytesseract

from vaidh.ingest.pdf_text import extract_text, ocr_reason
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
    failed_step: str | None = None
    error_type: str | None = None


def failed(path: str, page_number: int, step: str, error: Exception) -> PageText:
    return PageText(path, page_number, "", "failed", f"{step} failed: {error}", step, type(error).__name__)


def read_page(path: str, page_number: int, lang: str) -> PageText:
    try:
        native = extract_text(path, page_number)
    except Exception as error:
        # PyMuPDF raises several types for corrupt or missing files; all mean the page can't be opened.
        return failed(path, page_number, "open_pdf", error)
    reason = ocr_reason(native, lang)
    if reason is None:
        return PageText(path, page_number, native, "native", "native text passed checks")

    try:
        text = ocr_page(path, page_number, lang=TESSERACT_LANGS[lang])
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError) as error:
        return failed(path, page_number, "ocr", error)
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
