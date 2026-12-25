import hashlib
import json
from functools import lru_cache

import numpy as np

from vaidh.search.dense import get_model
from vaidh.search.passages import ARTIFACTS

VECTORS = ARTIFACTS / "sentence_embeddings.npy"
INDEX = ARTIFACTS / "sentence_index.json"
BATCH_SIZE = 64


def passage_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_sentence_vectors(passages: list[dict], split) -> None:
    index, texts = {}, []
    for passage in passages:
        sentences = split(passage)
        index[passage["passage_id"]] = {
            "text_sha256": passage_sha256(passage["text"]),
            "row": len(texts),
            "offsets": [s["offset_start"] for s in sentences],
        }
        texts += [s["text"] for s in sentences]
    vectors = get_model().encode(texts, normalize_embeddings=True, batch_size=BATCH_SIZE, show_progress_bar=True)
    np.save(VECTORS, vectors.astype(np.float32))
    INDEX.write_text(json.dumps(index), encoding="utf-8")


@lru_cache(maxsize=1)
def load_sentence_vectors() -> tuple[dict, np.ndarray] | None:
    if not VECTORS.exists() or not INDEX.exists():
        return None
    # Memory-mapped, so only the rows a query touches are read from disk.
    return json.loads(INDEX.read_text(encoding="utf-8")), np.load(VECTORS, mmap_mode="r")


def stored_vector(sentence: dict) -> np.ndarray | None:
    loaded = load_sentence_vectors()
    if loaded is None:
        return None
    index, vectors = loaded
    entry = index.get(sentence["passage_id"])
    # A changed passage text means the stored vectors are stale for it.
    if entry is None or entry["text_sha256"] != sentence["passage_sha256"]:
        return None
    try:
        position = entry["offsets"].index(sentence["offset_start"])
    except ValueError:
        return None
    return vectors[entry["row"] + position]
