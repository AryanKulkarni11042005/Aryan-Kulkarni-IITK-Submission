import csv
import gc
import json
import logging
import random
from collections import Counter

import torch

from scripts.build_rerank_pairs import REVIEW
from scripts.rerank_exclusions import eligible_passages
from vaidh.core.device import best_device
from vaidh.ingest.pdf_text import ROOT
from vaidh.rerank.reranker import BASE_MODEL, RERANKERS, Reranker
from vaidh.rerank.training_data import SEED, used_rows

LOG_FILE = ROOT / "logs" / "reranker_training.log"
SETTINGS = ROOT / "reports" / "reranker_settings.json"
LEARNING_RATES = (1e-5, 3e-5)
MAX_EPOCHS = 3
BATCH_SIZE = 8
K = 5
DEVICE = best_device()
CONFIGS = ("hardneg", "randneg")
CHECKING_METHOD = "read each passage in its document context"


def setup_logging() -> logging.Logger:
    LOG_FILE.parent.mkdir(exist_ok=True)
    log = logging.getLogger("reranker_training")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in (logging.FileHandler(LOG_FILE, mode="w"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
    return log


def read_rows() -> list[dict]:
    with open(REVIEW, encoding="utf-8", newline="") as file:
        rows = [{**r, "label": int(r["label"])} for r in csv.DictReader(file)]
    return used_rows(rows)


def pair_counts(rows: list[dict]) -> dict:
    by_question = Counter((r["split"], r["question_id"], r["role"]) for r in rows)
    questions = sorted({(r["split"], r["question_id"]) for r in rows})
    family_of = {r["question_id"]: r["case_family_id"] for r in rows if r["role"] == "relevant"}
    return {
        "per_question": {
            q: {
                "split": s,
                "family": family_of[q],
                **{role: by_question[(s, q, role)] for role in ("relevant", "hard_negative", "easy_negative")},
            }
            for s, q in questions
        },
        "per_family": dict(Counter(f"{r['split']}:{family_of[r['question_id']]}" for r in rows)),
        "per_split": dict(Counter(r["split"] for r in rows)),
    }


def random_negatives(rows: list[dict], log: logging.Logger) -> list[dict]:
    pool = [p for passages in eligible_passages(log).values() for p in passages]
    val_families = {r["case_family_id"] for r in rows if r["split"] == "val"}
    train_families = {r["case_family_id"] for r in rows if r["split"] == "train"}
    replaced = []
    for row in rows:
        if row["role"] != "hard_negative":
            replaced.append(row)
            continue
        # Same split, same count: a random passage from another document of the same split's allowed families.
        blocked = val_families if row["split"] == "train" else train_families
        used = {r["document_id"] for r in rows if r["question_id"] == row["question_id"]}
        candidates = [p for p in pool if p["document_id"] not in used and p["case_family_id"] not in blocked]
        passage = random.Random(f"{SEED}-{row['row_id']}").choice(candidates)
        replaced.append(
            {
                **row,
                "role": "random_negative",
                "passage_id": passage["passage_id"],
                "passage_text": passage["text"],
                "document_id": passage["document_id"],
                "case_family_id": passage["case_family_id"],
            }
        )
    return replaced


def batches(rows: list[dict], epoch_seed: int) -> list[list[dict]]:
    order = rows[:]
    random.Random(epoch_seed).shuffle(order)
    return [order[i : i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]


def train_epoch(reranker: Reranker, rows: list[dict], optimizer, epoch_seed: int) -> float:
    reranker.model.train()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    total = 0.0
    for batch in batches(rows, epoch_seed):
        for question, group in group_by_question(batch).items():
            logits = reranker.model(**reranker.encode(question, [r["passage_text"] for r in group])).logits.squeeze(-1)
            loss = loss_fn(logits, torch.tensor([float(r["label"]) for r in group])) * len(group) / len(batch)
            loss.backward()
            total += loss.item() * len(batch)
        optimizer.step()
        optimizer.zero_grad()
    reranker.model.eval()
    return total / len(rows)


def group_by_question(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["question"], []).append(r)
    return groups


def mrr_at_5(scored: list[tuple[float, int]]) -> float:
    ranked = sorted(scored, key=lambda item: -item[0])[:K]
    return next((1 / n for n, (_, label) in enumerate(ranked, start=1) if label == 1), 0.0)


def validate(reranker: Reranker, rows: list[dict]) -> tuple[float, float]:
    mrrs, losses = [], []
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for question, group in group_by_question(rows).items():
        scores = reranker.score(question, [r["passage_text"] for r in group])
        labels = [r["label"] for r in group]
        mrrs.append(mrr_at_5(list(zip(scores, labels))))
        losses.append(loss_fn(torch.tensor(scores), torch.tensor(labels, dtype=torch.float)).item())
    return sum(mrrs) / len(mrrs), sum(losses) / len(losses)


def fresh_reranker() -> Reranker:
    torch.manual_seed(SEED)
    return Reranker(BASE_MODEL, DEVICE)


def run_grid(config: str, train: list[dict], val: list[dict], log: logging.Logger) -> list[dict]:
    grid = []
    for lr in LEARNING_RATES:
        reranker = fresh_reranker()
        optimizer = torch.optim.AdamW(reranker.model.parameters(), lr=lr)
        # Constant learning rate, so the checkpoint after epoch n equals a run of n epochs.
        for epoch in range(1, MAX_EPOCHS + 1):
            loss = train_epoch(reranker, train, optimizer, SEED + epoch)
            mrr, val_loss = validate(reranker, val)
            log.info(
                f"{config} lr={lr:g} epoch={epoch} train_loss={loss:.4f} val_mrr@5={mrr:.4f} val_loss={val_loss:.4f}"
            )
            grid.append(
                {
                    "config": config,
                    "lr": lr,
                    "epochs": epoch,
                    "train_loss": round(loss, 4),
                    "val_mrr_at_5": round(mrr, 4),
                    "val_loss": round(val_loss, 4),
                }
            )
        reranker.close()
    return grid


def best(grid: list[dict]) -> dict:
    # Ties on MRR@5 are broken by lower validation loss, then by fewer epochs and the smaller lr.
    return min(grid, key=lambda g: (-g["val_mrr_at_5"], g["val_loss"], g["epochs"], g["lr"]))


def train_final(config: str, rows: list[dict], lr: float, epochs: int, log: logging.Logger) -> None:
    reranker = fresh_reranker()
    optimizer = torch.optim.AdamW(reranker.model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        loss = train_epoch(reranker, rows, optimizer, SEED + epoch)
        log.info(f"final {config} lr={lr:g} epoch={epoch} train_loss={loss:.4f} on {len(rows)} pairs")
    RERANKERS[config].mkdir(parents=True, exist_ok=True)
    reranker.model.save_pretrained(RERANKERS[config])
    reranker.tokenizer.save_pretrained(RERANKERS[config])
    reranker.close()


def base_validation(val: list[dict]) -> dict:
    reranker = fresh_reranker()
    mrr, loss = validate(reranker, val)
    reranker.close()
    return {"val_mrr_at_5": round(mrr, 4), "val_loss": round(loss, 4)}


def main() -> None:
    log = setup_logging()
    rows = read_rows()
    counts = pair_counts(rows)
    log.info(f"verified pairs used: {counts['per_split']} (checking method: {CHECKING_METHOD})")
    data = {"hardneg": rows, "randneg": random_negatives(rows, log)}
    val = [r for r in rows if r["split"] == "val"]

    base = base_validation(val)
    log.info(f"base model, no fine-tuning: val_mrr@5={base['val_mrr_at_5']:.4f} val_loss={base['val_loss']:.4f}")
    grids = {c: run_grid(c, [r for r in data[c] if r["split"] == "train"], val, log) for c in CONFIGS}
    best_per_config = {c: best(grids[c]) for c in CONFIGS}
    preferred = best(list(best_per_config.values()))
    log.info(f"preferred on validation: {preferred}")

    for config in CONFIGS:
        gc.collect()
        train_final(config, data[config], preferred["lr"], preferred["epochs"], log)

    SETTINGS.write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                "loss": "binary cross-entropy on (question, passage) pairs",
                "device": DEVICE,
                "batch_size": BATCH_SIZE,
                "max_tokens": 256,
                "seed": SEED,
                "optimizer": "AdamW, constant learning rate, no warmup",
                "selection": "validation MRR@5 averaged over validation questions; ties by validation BCE loss",
                "verification": {"rule": "only rows with verified = yes", "checking_method": CHECKING_METHOD, **counts},
                "ablation": {
                    "hardneg": "training negatives are the verified hard negatives (plus the easy negative)",
                    "randneg": "each hard negative replaced by a random passage from another "
                    "train-split document, same count",
                },
                "base_model_validation": base,
                "grid": grids["hardneg"] + grids["randneg"],
                "best_per_config": best_per_config,
                "preferred": preferred,
                "final_training": {
                    "pairs": "all verified train and validation pairs",
                    "lr": preferred["lr"],
                    "epochs": preferred["epochs"],
                    "pair_count": len(rows),
                    "outputs": {c: str(RERANKERS[c].relative_to(ROOT)) for c in CONFIGS},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log.info(f"saved {SETTINGS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
