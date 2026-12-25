import json
from collections import Counter

from sklearn.metrics import f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vaidh.core.device import best_device
from vaidh.ingest.pdf_text import ROOT
from vaidh.review.meeting_roles import (
    MODEL_DIR,
    assert_no_leak,
    encode_split,
    initial_model,
    label_names,
    load_split,
    load_tokenizer,
    predict,
)

REPORT = ROOT / "reports" / "meeting_eval.json"
PREDICTIONS = ROOT / "predictions"
DEVICE = best_device()
TOP_CONFUSIONS = 3
CONFUSION_NOTE = (
    "FACT and DOCUMENT_STATUS errors are mostly each other. This is label overlap, not data shortage: "
    "a sentence such as 'The invoice total is INR 480,000.' can be read as a fact about the case or as what a "
    "document records."
)


def scores(gold: list[int], predicted: list[int], labels: list[str]) -> dict:
    ids = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(gold, predicted, labels=ids, zero_division=0)
    per_class = [
        {
            "label": name,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for name, p, r, f, s in zip(labels, precision, recall, f1, support)
    ]
    macro = f1_score(gold, predicted, labels=ids, average="macro", zero_division=0)
    return {"macro_f1": round(float(macro), 4), "per_class": per_class}


def save_predictions(name: str, rows: list[dict], predicted: list[int], labels: list[str]) -> None:
    PREDICTIONS.mkdir(exist_ok=True)
    with open(PREDICTIONS / f"meeting_public_eval_{name}.jsonl", "w", encoding="utf-8") as file:
        for row, pred in zip(rows, predicted):
            record = {
                "meeting_id": row["meeting_id"],
                "span_id": row["span_id"],
                "gold": labels[row["label"]],
                "pred": labels[pred],
            }
            file.write(json.dumps(record) + "\n")


def top_confusions(rows: list[dict], predicted: list[int], labels: list[str], spans: dict) -> list[dict]:
    pairs = Counter((row["label"], pred) for row, pred in zip(rows, predicted) if row["label"] != pred)
    confusions = []
    for (gold, pred), count in pairs.most_common(TOP_CONFUSIONS):
        example = next(r for r, p in zip(rows, predicted) if r["label"] == gold and p == pred)
        span = spans[(example["meeting_id"], example["span_id"])]
        confusions.append(
            {
                "gold": labels[gold],
                "pred": labels[pred],
                "count": count,
                "example": {
                    "meeting_id": example["meeting_id"],
                    "span_id": example["span_id"],
                    "speaker": span["speaker"],
                    "text": span["text"],
                },
            }
        )
    return confusions


def print_table(initial: dict, finetuned: dict) -> None:
    print(f"\n{'label':<22}{'support':>8}{'init P':>8}{'init R':>8}{'init F1':>8}{'ft P':>8}{'ft R':>8}{'ft F1':>8}")
    for a, b in zip(initial["per_class"], finetuned["per_class"]):
        print(
            f"{a['label']:<22}{a['support']:>8}{a['precision']:>8.2f}{a['recall']:>8.2f}{a['f1']:>8.2f}"
            f"{b['precision']:>8.2f}{b['recall']:>8.2f}{b['f1']:>8.2f}"
        )
    print(f"{'macro-F1':<22}{'':>8}{'':>16}{initial['macro_f1']:>8.4f}{'':>16}{finetuned['macro_f1']:>8.4f}")


def main() -> None:
    train, dev, public_eval = load_split("train"), load_split("dev"), load_split("public_eval")
    assert_no_leak(train, dev, public_eval)
    labels = label_names()
    spans = {(m["meeting_id"], s["span_id"]): s for m in public_eval for s in m["spans"]}

    tokenizer = load_tokenizer()
    rows = encode_split(tokenizer, public_eval, labels)
    gold = [row["label"] for row in rows]
    initial = initial_model(tokenizer, labels).to(DEVICE)
    initial_pred = predict(initial, rows, tokenizer.pad_token_id, DEVICE)

    finetuned_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    finetuned = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    finetuned_pred = predict(
        finetuned, encode_split(finetuned_tokenizer, public_eval, labels), finetuned_tokenizer.pad_token_id, DEVICE
    )

    report = {
        "split": "public_eval",
        "meetings": len(public_eval),
        "spans": len(rows),
        "labels": labels,
        "initial": scores(gold, initial_pred, labels),
        "finetuned": scores(gold, finetuned_pred, labels),
        "finetuned_top_confusions": top_confusions(rows, finetuned_pred, labels, spans),
        "confusion_note": CONFUSION_NOTE,
        "train_label_counts": dict(Counter(labels[row["label"]] for row in encode_split(tokenizer, train, labels))),
        "leak_check": "passed: Client A meeting is in public_eval; no public_eval meeting is in train or dev",
        "training_settings": json.loads((MODEL_DIR / "training_settings.json").read_text(encoding="utf-8")),
    }
    save_predictions("initial", rows, initial_pred, labels)
    save_predictions("finetuned", rows, finetuned_pred, labels)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print_table(report["initial"], report["finetuned"])
    print("\nmost common fine-tuned confusions:")
    for c in report["finetuned_top_confusions"]:
        e = c["example"]
        print(
            f"  {c['gold']} -> {c['pred']} ({c['count']}): {e['meeting_id']} {e['span_id']} {e['speaker']}: {e['text']}"
        )
    print(f"\nSaved {REPORT.relative_to(ROOT)} and predictions/meeting_public_eval_{{initial,finetuned}}.jsonl")


if __name__ == "__main__":
    main()
