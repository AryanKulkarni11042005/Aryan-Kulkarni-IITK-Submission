import pickle
import re

import numpy as np
from rank_bm25 import BM25Okapi

from vaidh.search.passages import ARTIFACTS

SPARSE_INDEX = ARTIFACTS / "sparse_index.pkl"
# [^\W_] is "letter or digit" in any script, so numbers like 74 and 2005 stay as tokens.
TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def top_k(ids: list[str], scores: np.ndarray, k: int) -> list[tuple[str, float]]:
    order = np.argsort(-scores, kind="stable")[:k]
    return [(ids[i], float(scores[i])) for i in order]


class SparseIndex:
    def __init__(self, passages: list[dict]) -> None:
        self.ids = [passage["passage_id"] for passage in passages]
        self.position = {passage_id: i for i, passage_id in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(passage["text"]) for passage in passages])

    def search(self, query: str, candidate_ids: list[str], k: int) -> list[tuple[str, float]]:
        if not candidate_ids:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        positions = [self.position[passage_id] for passage_id in candidate_ids]
        return top_k(candidate_ids, scores[positions], k)

    def save(self) -> None:
        with open(SPARSE_INDEX, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load() -> "SparseIndex":
        with open(SPARSE_INDEX, "rb") as file:
            return pickle.load(file)
