import json
from dataclasses import asdict

from vaidh.core.registry import Registry
from vaidh.ingest.entities import Entity, extract_entities
from vaidh.ingest.extract import read_page
from vaidh.ingest.pdf_text import ROOT

ENTITIES_REPORT = ROOT / "reports" / "entities.json"
CHECK_FILE = ROOT / "reports" / "entity_check.json"
PAGE = 1
DOCUMENTS = [
    ("matter-a-petition", "v1"),
    ("matter-a-response", "v1"),
    ("matter-a-response", "v2"),
    ("controlled-ocr-en", "v1"),
    ("controlled-ocr-hi", "v1"),
]


def document_entities(registry: Registry, document_id: str, version_id: str) -> tuple[str, list[Entity]]:
    version = registry.get(document_id, version_id)
    page = read_page(version.path, PAGE, version.language)
    return page.method, extract_entities(page.text, document_id, version_id, PAGE, version.language)


def print_entities(document_id: str, version_id: str, method: str, entities: list[Entity]) -> None:
    print(f"\n{document_id} {version_id} (page {PAGE}, {method}): {len(entities)} entities")
    for e in entities:
        print(f"  {e.label:<13} {e.text!r:<40} p{e.page} {e.offset_start}-{e.offset_end}  {e.source}")


def write_check_template() -> None:
    # Only created once, so hand-filled expectations are never overwritten by a rerun.
    if CHECK_FILE.exists():
        print(f"Kept existing {CHECK_FILE.relative_to(ROOT)}")
        return
    template = {
        "note": "Fill 'expected' by hand from the page itself, not from any reference file.",
        "documents": [{"document_id": d, "version_id": v, "page": PAGE, "expected": []} for d, v in DOCUMENTS],
    }
    CHECK_FILE.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {CHECK_FILE.relative_to(ROOT)}")


def main() -> None:
    registry = Registry.load()
    report = []
    for document_id, version_id in DOCUMENTS:
        method, entities = document_entities(registry, document_id, version_id)
        print_entities(document_id, version_id, method, entities)
        report.append(
            {
                "document_id": document_id,
                "version_id": version_id,
                "page": PAGE,
                "text_method": method,
                "entities": [asdict(e) for e in entities],
            }
        )
    ENTITIES_REPORT.parent.mkdir(exist_ok=True)
    ENTITIES_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {ENTITIES_REPORT.relative_to(ROOT)}")
    write_check_template()


if __name__ == "__main__":
    main()
