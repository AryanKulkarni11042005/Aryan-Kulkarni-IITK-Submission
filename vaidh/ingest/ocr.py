import io
import os
import pymupdf
import pytesseract
from PIL import Image

from vaidh.ingest.pdf_text import ROOT

pytesseract.pytesseract.tesseract_cmd = os.environ.get("TESSERACT_CMD", "tesseract")

OCR_DPI = 300


def render_page(path: str, page_number: int, dpi: int = OCR_DPI) -> Image.Image:
    with pymupdf.open(ROOT / path) as doc:
        pixmap = doc[page_number-1].get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pixmap.tobytes("png")))


def ocr_page(path: str, page_number: int, lang: str = "eng") -> str:
    image = render_page(path, page_number)
    return pytesseract.image_to_string(image, lang=lang)


if __name__ == "__main__":
    print(ocr_page("data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, lang="eng"))
    print(ocr_page("data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, lang="hin+eng"))
