import json
import logging
import random
import time

import torch
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup

from vaidh.core.device import best_device
from vaidh.ingest.pdf_text import ROOT
from vaidh.review.meeting_roles import (
    CONTEXT_SPANS,
    MAX_TOKENS,
    MODEL_DIR,
    SEED,
    assert_no_leak,
    encode_split,
    initial_model,
    label_names,
    load_split,
    load_tokenizer,
    pad_batch,
    predict,
    release_cache,
    set_seed,
)

LOG_FILE = ROOT / "logs" / "meeting_training.log"
LEARNING_RATES = (2e-5, 5e-5)
MAX_EPOCHS = 4
BATCH_SIZE = 16
PROGRESS_EVERY = 50
WARMUP_FRACTION = 0.1
DEVICE = best_device()


def setup_logging() -> logging.Logger:
    LOG_FILE.parent.mkdir(exist_ok=True)
    # A named logger with propagate=False keeps library messages (e.g. HTTP requests) out of the log file.
    log = logging.getLogger("meeting_training")
    log.setLevel(logging.INFO)
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s %(message)s")
    for handler in (logging.FileHandler(LOG_FILE, mode="w"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    return log


def macro_f1(model, rows: list[dict], pad_id: int, n_labels: int) -> float:
    predictions = predict(model, rows, pad_id, DEVICE)
    gold = [row["label"] for row in rows]
    return f1_score(gold, predictions, labels=list(range(n_labels)), average="macro", zero_division=0)


def train_epoch(model, rows: list[dict], optimizer, scheduler, pad_id: int, epoch_seed: int, log) -> float:
    model.train()
    order = list(range(len(rows)))
    random.Random(epoch_seed).shuffle(order)
    total = 0.0
    for start in range(0, len(order), BATCH_SIZE):
        batch_rows = [rows[i] for i in order[start : start + BATCH_SIZE]]
        batch = pad_batch(batch_rows, pad_id, DEVICE)
        labels = torch.tensor([row["label"] for row in batch_rows], device=DEVICE)
        loss = model(**batch, labels=labels).loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        release_cache(DEVICE)
        total += loss.item() * len(batch_rows)
        step = start // BATCH_SIZE + 1
        if step % PROGRESS_EVERY == 0:
            log.info(f"  step {step}/{-(-len(rows) // BATCH_SIZE)} loss={loss.item():.4f}")
    return total / len(rows)


def run_learning_rate(lr: float, tokenizer, labels, train_rows, dev_rows, log, best: tuple | None) -> tuple:
    model = initial_model(tokenizer, labels).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    steps = MAX_EPOCHS * -(-len(train_rows) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRACTION * steps), steps)
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        loss = train_epoch(model, train_rows, optimizer, scheduler, tokenizer.pad_token_id, SEED + epoch, log)
        dev_f1 = macro_f1(model, dev_rows, tokenizer.pad_token_id, len(labels))
        log.info(
            f"lr={lr:g} epoch={epoch} train_loss={loss:.4f} dev_macro_f1={dev_f1:.4f} "
            f"seconds={time.perf_counter() - start:.0f}"
        )
        # Only the best state so far is kept in memory; one copy per epoch caused heavy swapping.
        if best is None or dev_f1 > best[0]:
            best = (dev_f1, lr, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    return best


def save_best(best: tuple, tokenizer, labels, log) -> None:
    dev_f1, lr, epoch, state = best
    model = initial_model(tokenizer, labels)
    model.load_state_dict(state)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    settings = {
        "learning_rate": lr,
        "epoch": epoch,
        "dev_macro_f1": dev_f1,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "seed": SEED,
        "context_spans": CONTEXT_SPANS,
        "max_tokens": MAX_TOKENS,
        "device": DEVICE,
    }
    (MODEL_DIR / "training_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log.info(f"chosen lr={lr:g} epoch={epoch} dev_macro_f1={dev_f1:.4f}; saved {MODEL_DIR.relative_to(ROOT)}")


def main() -> None:
    log = setup_logging()
    train, dev, public_eval = load_split("train"), load_split("dev"), load_split("public_eval")
    assert_no_leak(train, dev, public_eval)
    labels = label_names()
    tokenizer = load_tokenizer()
    train_rows, dev_rows = encode_split(tokenizer, train, labels), encode_split(tokenizer, dev, labels)
    log.info(f"device={DEVICE} train_spans={len(train_rows)} dev_spans={len(dev_rows)} labels={labels}")

    best = None
    for lr in LEARNING_RATES:
        set_seed()
        best = run_learning_rate(lr, tokenizer, labels, train_rows, dev_rows, log, best)
    save_best(best, tokenizer, labels, log)


if __name__ == "__main__":
    main()
