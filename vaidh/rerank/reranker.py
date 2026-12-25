import gc
import logging
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from vaidh.core.device import best_device
from vaidh.ingest.pdf_text import ROOT

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODELS = ROOT / "artifacts" / "models"
RERANKERS = {"hardneg": MODELS / "reranker_hardneg", "randneg": MODELS / "reranker_randneg"}
MAX_TOKENS = 256
BATCH_SIZE = 16

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, source: str | Path, device: str | None = None) -> None:
        self.device = device or best_device()
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source).to(self.device).eval()

    def encode(self, query: str, passages: list[str]) -> dict:
        batch = self.tokenizer(
            [query] * len(passages),
            passages,
            truncation="only_second",
            max_length=MAX_TOKENS,
            padding=True,
            return_tensors="pt",
        )
        return {name: tensor.to(self.device) for name, tensor in batch.items()}

    @torch.no_grad()
    def score(self, query: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(passages), BATCH_SIZE):
            logits = self.model(**self.encode(query, passages[start : start + BATCH_SIZE])).logits
            scores += logits.squeeze(-1).tolist()
        return scores

    def close(self) -> None:
        # Only one model is kept in memory at a time on the 8 GB machine.
        del self.model
        gc.collect()


def rerank(reranker: Reranker, query: str, results: list[dict]) -> list[dict]:
    scores = reranker.score(query, [r["text"] for r in results])
    paired = sorted(zip(results, scores), key=lambda item: -item[1])
    return [{**r, "rank": n, "hybrid_rank": r["rank"], "rerank_score": s} for n, (r, s) in enumerate(paired, start=1)]


def load_reranker(name: str) -> Reranker | None:
    path = RERANKERS[name]
    if not (path / "config.json").exists():
        return None
    return Reranker(path)


def rerank_or_fallback(name: str, query: str, results: list[dict]) -> tuple[list[dict], str | None]:
    reranker = load_reranker(name)
    if reranker is None:
        warning = f"reranker {name!r} not found at {RERANKERS[name].relative_to(ROOT)}; showing Hybrid order"
        log.warning(warning)
        return results, warning
    return rerank(reranker, query, results), None
