def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (char_a != char_b)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def normalise(text: str) -> str:
    return " ".join(text.split())


def cer(prediction: str, reference: str) -> float:
    prediction, reference = normalise(prediction), normalise(reference)
    return edit_distance(prediction, reference) / len(reference)


MIN_OVERLAP = 0.5


def is_hit(passage: dict, reference: dict) -> bool:
    if passage["document_id"] != reference["document_id"]:
        return False
    if passage["text_sha256"] != reference["text_sha256"]:
        return False
    overlap = min(passage["offset_end"], reference["offset_end"]) - max(
        passage["offset_start"], reference["offset_start"]
    )
    reference_length = reference["offset_end"] - reference["offset_start"]
    return overlap >= MIN_OVERLAP * reference_length


def recall_at_k(results: list[dict], references: list[dict], k: int = 5) -> float:
    top = results[:k]
    found = sum(any(is_hit(result, reference) for result in top) for reference in references)
    return found / len(references)


def mrr_at_k(results: list[dict], references: list[dict], k: int = 5) -> float:
    for rank, result in enumerate(results[:k], start=1):
        if any(is_hit(result, reference) for reference in references):
            return 1 / rank
    return 0.0


def dedupe_by_document(results: list[dict]) -> list[dict]:
    seen: set[str] = set()
    deduped = []
    for result in results:
        if result["document_id"] in seen:
            continue
        seen.add(result["document_id"])
        deduped.append({**result, "rank": len(deduped) + 1})
    return deduped


def doc_recall_at_k(results: list[dict], references: list[dict], k: int = 5) -> float:
    reference_documents = {reference["document_id"] for reference in references}
    top_documents = {result["document_id"] for result in dedupe_by_document(results)[:k]}
    return len(reference_documents & top_documents) / len(reference_documents)


def doc_mrr_at_k(results: list[dict], references: list[dict], k: int = 5) -> float:
    reference_documents = {reference["document_id"] for reference in references}
    for rank, result in enumerate(dedupe_by_document(results)[:k], start=1):
        if result["document_id"] in reference_documents:
            return 1 / rank
    return 0.0
