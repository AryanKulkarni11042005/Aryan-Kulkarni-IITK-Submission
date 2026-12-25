import re
from pathlib import Path

from vaidh.ingest.pdf_text import ROOT

APP_CODE = [ROOT / "app.py", *sorted((ROOT / "vaidh").rglob("*.py"))]
# Gold and reference names that app logic must never read; only scoring scripts in scripts/ may.
FORBIDDEN = re.compile(
    r"retrieval_reference_passages|claim_checks|reference_status|review_example|ocr_ground_truth"
    r"|public_eval\.jsonl|dev\.jsonl|train\.jsonl|load_split\("
)
# Training code may read meeting labels; it lives in vaidh/review/meeting_roles.py via load_split(split).
ALLOWED = {ROOT / "vaidh" / "review" / "meeting_roles.py"}


def violations(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()}" for n, line in enumerate(lines, 1) if FORBIDDEN.search(line)
    ]


def main() -> None:
    found = [v for path in APP_CODE if path not in ALLOWED for v in violations(path)]
    for violation in found:
        print(violation)
    assert not found, f"{len(found)} reference/gold file references in app code"
    print(f"OK: {len(APP_CODE)} app files checked, no reference or gold file names outside scoring scripts")


if __name__ == "__main__":
    main()
