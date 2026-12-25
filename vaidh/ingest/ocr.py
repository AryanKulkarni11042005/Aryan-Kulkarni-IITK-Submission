import io
import os
import platform
import shutil
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from vaidh.ingest.pdf_text import ROOT

OCR_DPI = 300
WINDOWS_TESSERACT = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")


def find_tesseract() -> str:
    found = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if found:
        return found
    if platform.system() == "Windows" and WINDOWS_TESSERACT.exists():
        return str(WINDOWS_TESSERACT)
    # Not found: pytesseract then raises TesseractNotFoundError, which read_page reports as a failed OCR step.
    return "tesseract"


pytesseract.pytesseract.tesseract_cmd = find_tesseract()


def render_page(path: str, page_number: int, dpi: int = OCR_DPI) -> Image.Image:
    with pymupdf.open(ROOT / path) as doc:
        pixmap = doc[page_number - 1].get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pixmap.tobytes("png")))


def ocr_page(path: str, page_number: int, lang: str = "eng") -> str:
    image = render_page(path, page_number)
    return pytesseract.image_to_string(image, lang=lang)
