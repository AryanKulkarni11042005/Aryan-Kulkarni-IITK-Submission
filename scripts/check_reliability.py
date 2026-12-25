import json

import pytesseract

from vaidh.core.access import NOT_AVAILABLE, read_matter_artifact
from vaidh.core.cache import ResultCache, cached_claim, cached_comparison, switch_active_version
from vaidh.core.registry import Registry
from vaidh.ingest.extract import read_page
from vaidh.ingest.pdf_text import ROOT
from vaidh.rerank import reranker
from vaidh.search.client_files import client_file_search, scope_check

REPORT = ROOT / "reports" / "reliability.json"
QUESTION = "What is the status of invoice INV-2026-017?"
MATTERS = ("matter-a", "matter-b")
DEMO_DIR = ROOT / "artifacts" / "failure_demo"
CORRUPT_PDF = DEMO_DIR / "corrupt.pdf"
SCAN = "data/raw_pdfs/controlled_ocr_en_scan.pdf"


def payment_dates(comparison: dict) -> list[str]:
    return [d["payment_date"]["value"] for d in comparison["documents"]]


def invoice_answers(registry: Registry) -> dict:
    results = {m: client_file_search(registry, m, QUESTION) for m in MATTERS}
    checks = {
        "matter-b": scope_check(registry, results["matter-b"], "matter-a"),
        "matter-a": scope_check(registry, results["matter-a"], "matter-b"),
    }
    assert checks["matter-b"]["passed"], f"matter-b output leaks matter-a content: {checks['matter-b']}"
    assert checks["matter-a"]["passed"], f"matter-a output leaks matter-b content: {checks['matter-a']}"
    for matter_id, result in results.items():
        print(f"\n{matter_id}: {QUESTION}")
        print("  payment statements in documents naming the invoice:")
        for s in result["status_statements"]:
            values = ", ".join(v["text"] for v in s["values"])
            print(
                f"  [{s['document_id']} {s['version_id']} p{s['page']} {s['offset_start']}-{s['offset_end']}] "
                f"{s['text']}  ({values})"
            )
        print("  other matching sentences:")
        for s in result["client_sentences"]:
            values = ", ".join(v["text"] for v in s["values"])
            print(
                f"  [{s['document_id']} {s['version_id']} p{s['page']} {s['offset_start']}-{s['offset_end']}] "
                f"{s['text']}  ({values})"
            )
        print(f"  library: {[r['passage_id'] for r in result['library']]}")
        print(f"  scope check: {checks[matter_id]}")
    return {"answers": results, "scope_checks": checks}


def meeting_access() -> dict:
    access = {}
    for matter_id in MATTERS:
        transcript = read_matter_artifact(matter_id, "matter-a", "meeting_transcript.txt")
        access[matter_id] = "available" if transcript else NOT_AVAILABLE
    assert access["matter-b"] == NOT_AVAILABLE
    print(f"\nmeeting transcript of matter-a, as seen by each client: {access}")
    return access


def cache_invalidation(registry: Registry) -> dict:
    cache = ResultCache()
    claim = "The reply says that INR 480,000 was paid on 28 March 2026."
    cited = {"document_id": "matter-a-response", "version_id": "v1", "page": 1, "offset_start": 307, "offset_end": 360}
    before = cached_comparison(cache, registry, "matter-a")
    cached_comparison(cache, registry, "matter-a")
    cached_claim(cache, registry, claim, cited, "matter-a")
    entries_before = len(cache)
    removed = switch_active_version(registry, cache, "matter-a-response", "v2")
    after = cached_comparison(cache, registry, "matter-a")
    outcome = {
        "entries_before_switch": entries_before,
        "removed_on_switch": removed,
        "hits": cache.hits,
        "misses": cache.misses,
        "payment_dates_v1": payment_dates(before),
        "payment_dates_v2": payment_dates(after),
    }
    registry.set_active("matter-a-response", "v1")
    print(f"\ncache: {outcome}")
    assert removed == entries_before and payment_dates(before) != payment_dates(after)
    return outcome


def failures() -> dict:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    CORRUPT_PDF.write_bytes(b"%PDF-1.4\nthis file is deliberately truncated")
    corrupt = read_page(str(CORRUPT_PDF.relative_to(ROOT)), 1, "en")
    original = pytesseract.pytesseract.tesseract_cmd
    pytesseract.pytesseract.tesseract_cmd = "/nonexistent/tesseract"
    no_tesseract = read_page(SCAN, 1, "en")
    pytesseract.pytesseract.tesseract_cmd = original

    saved = reranker.RERANKERS["hardneg"]
    reranker.RERANKERS["hardneg"] = ROOT / "artifacts" / "models" / "missing_reranker"
    results = [{"passage_id": "x", "text": "t", "rank": 1}]
    order, warning = reranker.rerank_or_fallback("hardneg", "q", results)
    reranker.RERANKERS["hardneg"] = saved

    outcome = {
        "corrupt_pdf": {k: corrupt.__dict__[k] for k in ("method", "failed_step", "error_type", "reason")},
        "missing_tesseract": {k: no_tesseract.__dict__[k] for k in ("method", "failed_step", "error_type", "reason")},
        "missing_reranker": {"warning": warning, "order_unchanged": order == results},
    }
    print(f"\nfailures: {json.dumps(outcome, indent=2)}")
    assert corrupt.method == "failed" and no_tesseract.method == "failed" and warning
    return outcome


def main() -> None:
    registry = Registry.load()
    report = {
        "invoice_question": invoice_answers(registry),
        "meeting_access": meeting_access(),
        "cache": cache_invalidation(registry),
        "failures": failures(),
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
