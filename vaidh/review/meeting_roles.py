import json
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase

from vaidh.ingest.pdf_text import ROOT

BASE_MODEL = "distilroberta-base"
MEETINGS = ROOT / "data" / "meetings"
LABEL_SCHEMA = MEETINGS / "label_schema.json"
MODEL_DIR = ROOT / "artifacts" / "models" / "meeting_roles"
CLIENT_A_MEETING = "matter-a-meeting"

CONTEXT_SPANS = 2
MAX_TOKENS = 256
SEED = 13
TARGET_OPEN, TARGET_CLOSE = "<target>", "</target>"


def label_names() -> list[str]:
    schema = json.loads(LABEL_SCHEMA.read_text(encoding="utf-8"))
    return [label["name"] for label in sorted(schema["labels"], key=lambda label: label["id"])]


def load_split(split: str) -> list[dict]:
    with open(MEETINGS / f"{split}.jsonl", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def assert_no_leak(train: list[dict], dev: list[dict], public_eval: list[dict]) -> None:
    held_out = {meeting["meeting_id"] for meeting in public_eval}
    assert CLIENT_A_MEETING in held_out, "Client A meeting must be in public_eval"
    for name, split in (("train", train), ("dev", dev)):
        leaked = held_out & {meeting["meeting_id"] for meeting in split}
        assert not leaked, f"public_eval meetings found in {name}: {leaked}"


def speaker_line(span: dict) -> str:
    return f"{span['speaker']}: {span['text']}"


def fit_tokens(tokenizer: PreTrainedTokenizerBase, before: list[str], target: str, after: list[str]) -> list[int]:
    target_ids = tokenizer.encode(f"{TARGET_OPEN} {target} {TARGET_CLOSE}", add_special_tokens=False)
    before_ids = tokenizer.encode(" ".join(before), add_special_tokens=False) if before else []
    after_ids = tokenizer.encode(" ".join(after), add_special_tokens=False) if after else []
    # The target is always kept whole; context is trimmed from the far ends, split evenly.
    budget = max(0, MAX_TOKENS - 2 - len(target_ids))
    keep_after = min(len(after_ids), max(budget // 2, budget - len(before_ids)))
    keep_before = min(len(before_ids), budget - keep_after)
    body = before_ids[len(before_ids) - keep_before :] + target_ids + after_ids[:keep_after]
    return [tokenizer.cls_token_id] + body[: MAX_TOKENS - 2] + [tokenizer.sep_token_id]


def meeting_inputs(tokenizer: PreTrainedTokenizerBase, meeting: dict) -> list[list[int]]:
    lines = [speaker_line(span) for span in meeting["spans"]]
    inputs = []
    for i, line in enumerate(lines):
        before = lines[max(0, i - CONTEXT_SPANS) : i]
        after = lines[i + 1 : i + 1 + CONTEXT_SPANS]
        inputs.append(fit_tokens(tokenizer, before, line, after))
    return inputs


def encode_split(tokenizer: PreTrainedTokenizerBase, meetings: list[dict], labels: list[str]) -> list[dict]:
    label_id = {name: i for i, name in enumerate(labels)}
    rows = []
    for meeting in meetings:
        for span, input_ids in zip(meeting["spans"], meeting_inputs(tokenizer, meeting)):
            rows.append(
                {
                    "meeting_id": meeting["meeting_id"],
                    "span_id": span["span_id"],
                    "input_ids": input_ids,
                    "label": label_id[span["label"]],
                }
            )
    return rows


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.add_special_tokens({"additional_special_tokens": [TARGET_OPEN, TARGET_CLOSE]})
    return tokenizer


def initial_model(tokenizer: PreTrainedTokenizerBase, labels: list[str]):
    # Seeding first makes the "fresh head" identical for the initial baseline and the fine-tuning start.
    set_seed()
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
    )
    model.resize_token_embeddings(len(tokenizer))
    return model


def pad_batch(rows: list[dict], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    width = max(len(row["input_ids"]) for row in rows)
    ids = [row["input_ids"] + [pad_id] * (width - len(row["input_ids"])) for row in rows]
    mask = [[1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"])) for row in rows]
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(mask, device=device),
    }


@torch.no_grad()
def release_cache(device: str) -> None:
    # Batches pad to different lengths, so the GPU caches buffers it never reuses; on 8 GB that means swapping.
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def predict(model, rows: list[dict], pad_id: int, device: str, batch_size: int = 32) -> list[int]:
    model.eval()
    predictions: list[int] = []
    for start in range(0, len(rows), batch_size):
        batch = pad_batch(rows[start : start + batch_size], pad_id, device)
        predictions.extend(model(**batch).logits.argmax(dim=-1).tolist())
        release_cache(device)
    return predictions
