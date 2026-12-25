import numpy as np
from sentence_transformers import CrossEncoder

from vaidh.core.device import best_device

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
THRESHOLD = 0.7

_model: CrossEncoder | None = None


def get_nli() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(NLI_MODEL, device=best_device())
    return _model


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def nli_scores(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    if not pairs:
        return []
    model = get_nli()
    labels = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]
    probabilities = softmax(np.atleast_2d(model.predict(pairs, show_progress_bar=False)))
    return [{label: round(float(p), 4) for label, p in zip(labels, row)} for row in probabilities]
