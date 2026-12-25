import json

from vaidh.core.metrics import cer, edit_distance, normalise
from vaidh.ingest.extract import read_page
from vaidh.ingest.pdf_text import ROOT

GROUND_TRUTH = ROOT / "data" / "references" / "ocr_ground_truth.jsonl"
REPORT = ROOT / "reports" / "ocr_eval.json"

CRITICAL_STRINGS = {
    "en": ["INR 480,000", "INR 80,000", "NOT", "OCR-2026-004"],
    "hi": ["4,80,000", "80,000", "नहीं", "OCR-2026-004"],
}


def load_rows() -> list[dict]:
    with open(GROUND_TRUTH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def missing_critical(prediction: str, reference: str, language: str) -> list[str]:
    prediction, reference = normalise(prediction), normalise(reference)
    return [
        s for s in CRITICAL_STRINGS[language]
        if s in reference and s not in prediction
    ]


def evaluate_row(row: dict) -> dict:
    page = read_page(row["path"], row["page"], row["language"])
    reference = row["reference_text"]
    return {
        "document_id": row["document_id"],
        "method": page.method,
        "reason": page.reason,
        "reference_length": len(normalise(reference)),
        "edit_count": edit_distance(normalise(page.text), normalise(reference)),
        "cer": cer(page.text, reference),
        "missing_critical": missing_critical(page.text, reference, row["language"]),
    }


def print_result(result: dict) -> None:
    print(result["document_id"])
    print(f"  method:           {result['method']}")
    print(f"  reason:           {result['reason']}")
    print(f"  reference length: {result['reference_length']}")
    print(f"  edit count:       {result['edit_count']}")
    print(f"  CER:              {result['cer'] * 100:.2f}%")
    print(f"  missing critical: {result['missing_critical'] or 'none'}")


def main() -> None:
    results = [evaluate_row(row) for row in load_rows()]
    for result in results:
        print_result(result)

    REPORT.parent.mkdir(exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print(f"Saved {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
