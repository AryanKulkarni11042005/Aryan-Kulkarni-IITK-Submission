import hashlib
import re
import unicodedata
from datetime import date, datetime

from vaidh.core.access import SHARED, can_see
from vaidh.core.registry import Citation, Registry
from vaidh.ingest.entities import NUMBER, get_nlp, rule_spans
from vaidh.review.compare import role
from vaidh.review.nli import THRESHOLD, nli_scores
from vaidh.search.passages import corpus_documents

SUPPORTED, UNSUPPORTED, NEEDS_REVIEW = "supported", "unsupported", "needs_review"
NOT_ACCESSIBLE = "cited evidence is not accessible to this matter"
DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%d/%m/%Y", "%Y-%m-%d")
ASSERTION_VERB = r"(?:asserts|says|states|claims|contends|alleges|submits)"
ASSERTION = re.compile(rf"\b{ASSERTION_VERB}\b", re.IGNORECASE)
FRAME = re.compile(rf"^(?:the \w+|it)\s+{ASSERTION_VERB}\s+(?:that\s+)?", re.IGNORECASE)
CLAIM_PARTIES = {
    "Petitioner": re.compile(r"\bpetition(?:er)?\b", re.IGNORECASE),
    "Respondent": re.compile(r"\b(?:reply|response|respondent)\b", re.IGNORECASE),
}
JUDGMENT = "judgment"
PRIVATE_PAYMENT_REASON = "a judgment in the public corpus cannot establish a private payment between these parties"
PAYMENT_WORDS = re.compile(r"\b(?:paid|pays|payment|received|receipt)\b", re.IGNORECASE)

_registry: Registry | None = None


def default_registry() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry.load()
    return _registry


def result(decision: str, reason: str, step: str, **extra) -> dict:
    return {"decision": decision, "reason": reason, "step": step, **extra}


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def is_visible(evidence: dict, matter_id: str, registry: Registry) -> bool:
    document_id, version_id = evidence["document_id"], evidence.get("version_id")
    if document_id in corpus_documents():
        return can_see(SHARED, matter_id)
    try:
        return can_see(registry.get(document_id, version_id).owner, matter_id)
    except KeyError:
        return False


def load_private_text(evidence: dict, matter_id: str, registry: Registry) -> tuple[str, str]:
    citation = Citation(
        evidence["document_id"],
        evidence["version_id"],
        evidence["page"],
        evidence["offset_start"],
        evidence["offset_end"],
    )
    text = registry.resolve(citation, matter_id)["text"]
    version = registry.get(evidence["document_id"], evidence["version_id"])
    return text, role(version) or "party"


def load_corpus_text(evidence: dict) -> tuple[str, str]:
    record = corpus_documents()[evidence["document_id"]]
    if hashlib.sha256(record["text"].encode("utf-8")).hexdigest() != record["text_sha256"]:
        raise ValueError(f"text_sha256 mismatch for {record['document_id']}")
    return record["text"][evidence["offset_start"] : evidence["offset_end"]], JUDGMENT


def load_evidence(evidence: dict, matter_id: str, registry: Registry) -> tuple[str, str]:
    if evidence["document_id"] in corpus_documents():
        return load_corpus_text(evidence)
    return load_private_text(evidence, matter_id, registry)


def amount_value(text: str) -> float:
    return float(re.search(NUMBER, text).group().replace(",", ""))


def amounts(text: str) -> set[float]:
    return {amount_value(text[s:e]) for kind, s, e, _ in rule_spans(text) if kind == "AMOUNT"}


def parse_date(text: str) -> date | None:
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def dates(text: str) -> set[date]:
    parsed = {parse_date(text[s:e]) for kind, s, e, _ in rule_spans(text) if kind == "DATE"}
    return {d for d in parsed if d}


def value_conflict(claim: str, evidence_text: str) -> str | None:
    for name, extract, show in (
        ("amount", amounts, lambda v: f"INR {v:,.0f}"),
        ("date", dates, lambda v: v.strftime("%d %B %Y")),
    ):
        claimed, stated = extract(claim), extract(evidence_text)
        missing = claimed - stated
        if missing and stated:
            claimed, found = ", ".join(map(show, sorted(missing))), ", ".join(map(show, sorted(stated)))
            return f"claim {name} {claimed} conflicts with evidence {name} {found}"
        if missing:
            return f"claim {name} {', '.join(map(show, sorted(missing)))} does not appear in the evidence"
    return None


def is_private_payment_from_judgment(claim: str, evidence_party: str) -> bool:
    return evidence_party == JUDGMENT and bool(PAYMENT_WORDS.search(claim) or amounts(claim))


def claim_party(claim: str) -> str | None:
    return next((party for party, pattern in CLAIM_PARTIES.items() if pattern.search(claim)), None)


def named_parties(claim: str) -> list[str]:
    return [ent.text for ent in get_nlp()(claim).ents if ent.label_ in {"ORG", "PERSON"}]


def attribution_problem(claim: str, evidence_party: str, evidence: dict) -> str | None:
    if ASSERTION.search(claim):
        party = claim_party(claim)
        if party and evidence_party != JUDGMENT and party != evidence_party:
            return f"claim attributes the statement to the {party} but the evidence is the {evidence_party}'s statement"
        return None
    if evidence_party != JUDGMENT:
        return f"claim is stated as established fact but the evidence is only the {evidence_party}'s assertion"
    judgment = corpus_documents()[evidence["document_id"]]["text"]
    absent = [name for name in named_parties(claim) if name not in judgment]
    if absent:
        return f"claim is stated as fact about {', '.join(absent)}, who do not appear in the cited judgment"
    return None


def strip_frame(text: str) -> str:
    return FRAME.sub("", normalise(text))


def nli_decision(claim: str, evidence_text: str) -> dict:
    scores = nli_scores([(strip_frame(evidence_text), strip_frame(claim))])[0]
    if scores["entailment"] >= THRESHOLD:
        return result(
            SUPPORTED, f"evidence entails the claim (entailment {scores['entailment']:.2f})", "nli", nli=scores
        )
    if scores["contradiction"] >= THRESHOLD:
        return result(
            UNSUPPORTED,
            f"evidence contradicts the claim (contradiction {scores['contradiction']:.2f})",
            "nli",
            nli=scores,
        )
    return result(
        NEEDS_REVIEW,
        f"NLI is not confident (entailment {scores['entailment']:.2f}, contradiction {scores['contradiction']:.2f})",
        "nli",
        nli=scores,
    )


def check_claim(claim_text: str, cited_evidence: dict, matter_id: str, registry: Registry | None = None) -> dict:
    registry = registry or default_registry()
    if not is_visible(cited_evidence, matter_id, registry):
        return result(UNSUPPORTED, NOT_ACCESSIBLE, "permission")
    try:
        evidence_text, evidence_party = load_evidence(cited_evidence, matter_id, registry)
    except (ValueError, KeyError, PermissionError) as error:
        return result(NEEDS_REVIEW, f"cited evidence could not be loaded: {error}", "load")
    if cited_evidence.get("exact_text") and normalise(evidence_text) != normalise(cited_evidence["exact_text"]):
        return result(NEEDS_REVIEW, "the cited text does not match the source at these offsets", "load")
    # Checked before values: a judgment's own amounts say nothing about this matter's payment.
    if is_private_payment_from_judgment(claim_text, evidence_party):
        return result(UNSUPPORTED, PRIVATE_PAYMENT_REASON, "source")
    conflict = value_conflict(claim_text, evidence_text)
    if conflict:
        return result(UNSUPPORTED, conflict, "values")
    problem = attribution_problem(claim_text, evidence_party, cited_evidence)
    if problem:
        return result(UNSUPPORTED, problem, "attribution")
    return nli_decision(claim_text, evidence_text)
