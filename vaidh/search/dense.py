import json

import numpy as np
from sentence_transformers import SentenceTransformer

from vaidh.core.device import best_device
from vaidh.search.passages import ARTIFACTS
from vaidh.search.sparse import top_k

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 32
EMBEDDINGS = ARTIFACTS / "dense_embeddings.npy"
EMBEDDING_IDS = ARTIFACTS / "dense_ids.json"

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device=best_device())
    return _model


class DenseIndex:
    def __init__(self, ids: list[str], embeddings: np.ndarray) -> None:
        self.ids = ids
        self.embeddings = embeddings
        self.position = {passage_id: i for i, passage_id in enumerate(ids)}

    @staticmethod
    def build(passages: list[dict]) -> "DenseIndex":
        embeddings = get_model().encode(
            [passage["text"] for passage in passages],
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return DenseIndex([passage["passage_id"] for passage in passages], embeddings)

    def search(self, query: str, candidate_ids: list[str], k: int) -> list[tuple[str, float]]:
        if not candidate_ids:
            return []
        query_vector = get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
        positions = [self.position[passage_id] for passage_id in candidate_ids]
        # Both sides are unit vectors, so the dot product is the cosine similarity.
        scores = self.embeddings[positions] @ query_vector
        return top_k(candidate_ids, scores, k)

    def save(self) -> None:
        np.save(EMBEDDINGS, self.embeddings)
        EMBEDDING_IDS.write_text(json.dumps(self.ids), encoding="utf-8")

    @staticmethod
    def load() -> "DenseIndex":
        ids = json.loads(EMBEDDING_IDS.read_text(encoding="utf-8"))
        return DenseIndex(ids, np.load(EMBEDDINGS))
