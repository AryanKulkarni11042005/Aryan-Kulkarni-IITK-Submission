import json
from collections import Counter

from vaidh.ingest.pdf_text import ROOT
from vaidh.review.claims import NEEDS_REVIEW, SUPPORTED, UNSUPPORTED, check_claim

CLAIMS = ROOT / "data" / "references" / "claim_checks.jsonl"
REPORT = ROOT / "reports" / "claims_eval.json"
COUNTERFACTUAL = ("C03", "C04")


def load_claims() -> list[dict]:
    with open(CLAIMS, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def coarse(reference_status: str) -> str:
    # Gold labels are fine-grained (e.g. supported_as_party_assertion, wrong_matter_evidence_...).
    if reference_status.startswith(SUPPORTED):
        return SUPPORTED
    return NEEDS_REVIEW if reference_status.startswith(NEEDS_REVIEW) else UNSUPPORTED


def run_checker(claims: list[dict]) -> list[dict]:
    # The checker only gets claim, evidence and matter; reference_status is read later, for scoring.
    return [check_claim(c["claim"], c["cited_evidence"], c["matter_id"]) for c in claims]


def score(rows: list[dict]) -> dict:
    gold_negative = [r for r in rows if r["expected"] != SUPPORTED]
    gold_supported = [r for r in rows if r["expected"] == SUPPORTED]
    return {
        "accuracy": round(sum(r["decision"] == r["expected"] for r in rows) / len(rows), 4),
        "false_acceptance_rate": round(sum(r["decision"] == SUPPORTED for r in gold_negative) / len(gold_negative), 4),
        "supported_accepted": f"{sum(r['decision'] == SUPPORTED for r in gold_supported)}/{len(gold_supported)}",
        "decision_counts": dict(Counter(r["decision"] for r in rows)),
        "expected_counts": dict(Counter(r["expected"] for r in rows)),
    }


def print_rows(rows: list[dict]) -> None:
    print(f"{'id':<5}{'decision':<14}{'expected':<14}{'ok':<4}{'reference_status':<66}reason")
    for r in rows:
        print(
            f"{r['claim_id']:<5}{r['decision']:<14}{r['expected']:<14}"
            f"{'✓' if r['decision'] == r['expected'] else '✗':<4}{r['reference_status']:<66}{r['reason']}"
        )


def print_counterfactual(rows: list[dict]) -> None:
    print("\nCounterfactual (same claim, different reply version):")
    for r in (row for row in rows if row["claim_id"] in COUNTERFACTUAL):
        print(f"  {r['claim_id']} {r['evidence_version']}: {r['claim']}")
        print(f"      evidence: {r['evidence_text']}")
        print(f"      -> {r['decision']}: {r['reason']}")


def evidence_text(claim: dict, decision: dict) -> str:
    # Evidence the matter may not see is never copied into the report either.
    if decision["step"] == "permission":
        return "(withheld: not accessible to this matter)"
    return " ".join(claim["cited_evidence"]["exact_text"].split())[:160]


def main() -> None:
    claims = load_claims()
    decisions = run_checker(claims)
    rows = [
        {
            "claim_id": c["claim_id"],
            "matter_id": c["matter_id"],
            "claim": c["claim"],
            "evidence_document": c["cited_evidence"]["document_id"],
            "evidence_version": c["cited_evidence"].get("version_id"),
            "evidence_text": evidence_text(c, d),
            **d,
            "expected": coarse(c["reference_status"]),
            "reference_status": c["reference_status"],
        }
        for c, d in zip(claims, decisions)
    ]
    metrics = score(rows)
    REPORT.write_text(json.dumps({"metrics": metrics, "claims": rows}, indent=2), encoding="utf-8")
    print_rows(rows)
    print_counterfactual(rows)
    print("\n" + json.dumps(metrics, indent=2))
    print(f"Saved {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
