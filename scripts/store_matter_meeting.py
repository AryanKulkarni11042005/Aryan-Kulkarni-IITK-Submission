import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vaidh.core.access import write_matter_artifact
from vaidh.ingest.pdf_text import ROOT
from vaidh.review.meeting_roles import MODEL_DIR, encode_split, label_names, load_split, pad_batch

MANIFEST = ROOT / "data" / "meetings" / "meeting_manifest.jsonl"
SPAN_FIELDS = ("span_id", "turn_id", "speaker", "offset_start", "offset_end", "text")


def private_meetings() -> list[dict]:
    with open(MANIFEST, encoding="utf-8") as file:
        entries = [json.loads(line) for line in file if line.strip()]
    return [e for e in entries if e.get("matter_id")]


@torch.no_grad()
def predict_with_confidence(model, rows: list[dict], pad_id: int) -> list[tuple[int, float]]:
    probabilities = model(**pad_batch(rows, pad_id, "cpu")).logits.softmax(dim=-1)
    best = probabilities.max(dim=-1)
    return list(zip(best.indices.tolist(), best.values.tolist()))


def store(entry: dict, meeting: dict, model, tokenizer, labels: list[str]) -> None:
    owner = entry["matter_id"]
    # Gold labels and split/origin fields stay behind; only span text and positions are copied.
    spans = [{field: span[field] for field in SPAN_FIELDS} for span in meeting["spans"]]
    rows = encode_split(tokenizer, [meeting], labels)
    predictions = predict_with_confidence(model, rows, tokenizer.pad_token_id)
    write_matter_artifact(owner, "meeting_transcript.txt", (ROOT / entry["path"]).read_text(encoding="utf-8"))
    write_matter_artifact(owner, "meeting_spans.jsonl", "".join(json.dumps(s) + "\n" for s in spans))
    write_matter_artifact(
        owner,
        "meeting_predictions.jsonl",
        "".join(
            json.dumps({"span_id": s["span_id"], "predicted": labels[p], "confidence": round(c, 4)}) + "\n"
            for s, (p, c) in zip(spans, predictions)
        ),
    )
    write_matter_artifact(
        owner,
        "meeting_info.json",
        json.dumps(
            {
                "meeting_id": meeting["meeting_id"],
                "meeting_date": entry["meeting_date"],
                "owner": owner,
                "transcript_sha256": entry["sha256"],
                "model": str(MODEL_DIR.relative_to(ROOT)),
            },
            indent=2,
        ),
    )
    print(f"stored {meeting['meeting_id']} for {owner}: {len(spans)} spans")


def main() -> None:
    labels = label_names()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
    meetings = {m["meeting_id"]: m for split in ("train", "dev", "public_eval") for m in load_split(split)}
    for entry in private_meetings():
        store(entry, meetings[entry["document_id"]], model, tokenizer, labels)


if __name__ == "__main__":
    main()
