from collections.abc import Callable

Check = tuple[str, Callable[[str], bool]]


def active_checks(court: str | None, decision_date_to: str | None, document_type: str | None) -> list[Check]:
    checks: list[Check] = []
    if court is not None:
        checks.append(("court", lambda value: value == court))
    if decision_date_to is not None:
        # ISO dates compare correctly as strings.
        checks.append(("decision_date", lambda value: value <= decision_date_to))
    if document_type is not None:
        checks.append(("document_type", lambda value: value == document_type))
    return checks


def exclusion_reason(passage: dict, checks: list[Check]) -> str | None:
    if any(passage[field] is None for field, _ in checks):
        return "excluded_missing_metadata"
    if not all(test(passage[field]) for field, test in checks):
        return "excluded_by_value"
    return None


def apply_filters(
    passages: list[dict],
    court: str | None = None,
    decision_date_to: str | None = None,
    document_type: str | None = None,
) -> tuple[list[str], dict]:
    checks = active_checks(court, decision_date_to, document_type)
    report = {
        "filters": {"court": court, "decision_date_to": decision_date_to, "document_type": document_type},
        "candidates_before": len(passages),
        "excluded_by_value": 0,
        "excluded_missing_metadata": 0,
    }
    kept_ids = []
    for passage in passages:
        reason = exclusion_reason(passage, checks)
        if reason:
            report[reason] += 1
        else:
            kept_ids.append(passage["passage_id"])
    report["kept"] = len(kept_ids)
    return kept_ids, report
