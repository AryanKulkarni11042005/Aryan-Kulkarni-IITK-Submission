from dataclasses import dataclass

import pytesseract

from vaidh.ingest.ocr import ocr_page
from vaidh.ingest.pdf_text import extract_text, ocr_reason

TESSERACT_LANGS = {"en": "eng", "hi": "hin+eng"}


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
