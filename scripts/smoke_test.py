import importlib
import sys
from collections.abc import Callable
from dataclasses import asdict

from vaidh.ingest.pdf_text import ROOT

REQUIRED_PYTHON = (3, 11)
IMPORTS = (
    "numpy",
    "torch",
    "transformers",
    "sentence_transformers",
    "spacy",
    "pymupdf",
    "pytesseract",
    "rank_bm25",
    "networkx",
    "streamlit",
    "sklearn",
    "psutil",
)
TESSERACT_LANGUAGES = ("eng", "hin")
REQUIRED_FILES = (
    "artifacts/passages.jsonl",
    "artifacts/sparse_index.pkl",
    "artifacts/dense_embeddings.npy",
    "artifacts/dense_ids.json",
    "artifacts/sentence_embeddings.npy",
    "artifacts/sentence_index.json",
    "artifacts/graph.json",
    "artifacts/models/reranker_hardneg/model.safetensors",
    "artifacts/models/reranker_randneg/model.safetensors",
    "artifacts/models/meeting_roles/model.safetensors",
    "artifacts/matters/matter-a/meeting_spans.jsonl",
    "artifacts/matters/matter-a/meeting_predictions.jsonl",
)
PREPARE = "uv run python -m scripts.build_passages, then scripts.build_indexes and scripts.build_graph"
INVOICE_QUESTION = "What is the status of invoice INV-2026-017?"
REPLY_CLAIM = "The reply says that INR 480,000 was paid on 28 March 2026."


class CheckFailed(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def python_version() -> str:
    require(sys.version_info[:2] >= REQUIRED_PYTHON, f"running {sys.version.split()[0]}")
    return sys.version.split()[0]


def imports() -> str:
    missing = []
    for name in IMPORTS:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    require(not missing, f"cannot import {', '.join(missing)}")
    return f"{len(IMPORTS)} packages"


def tesseract() -> str:
    import pytesseract

    from vaidh.ingest import ocr

    try:
        languages = set(pytesseract.get_languages(config=""))
    except (pytesseract.TesseractNotFoundError, OSError) as error:
        raise CheckFailed(f"tesseract not found ({type(error).__name__})") from error
    missing = [lang for lang in TESSERACT_LANGUAGES if lang not in languages]
    require(not missing, f"tesseract has no language data for {', '.join(missing)}")
    return f"{ocr.find_tesseract()} with {', '.join(TESSERACT_LANGUAGES)}"


def spacy_model() -> str:
    import spacy

    from vaidh.ingest.entities import SPACY_MODEL

    require(spacy.util.is_package(SPACY_MODEL), f"{SPACY_MODEL} is not installed")
    return SPACY_MODEL


def artifacts() -> str:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).exists()]
    require(not missing, f"missing {', '.join(missing)}")
    return f"{len(REQUIRED_FILES)} files"


def page_reading() -> str:
    from vaidh.ingest.extract import read_page

    page = read_page("data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "en")
    require(page.method == "ocr" and page.text.strip(), f"method {page.method}: {page.reason}")
    return f"scanned page read with {page.method}, {len(page.text)} characters"


def hybrid_search() -> str:
    from vaidh.search.hybrid import search

    results = search("hybrid", "What limit does Section 74 place on compensation for a penalty?", {}, k=5)
    require(len(results) == 5, f"{len(results)} results")
    return f"top result {results[0]['passage_id']}"


def claim_check() -> str:
    from vaidh.core.registry import Registry
    from vaidh.review.claims import SUPPORTED, check_claim

    registry = Registry.load()
    citation = asdict(registry.cite_sentence("matter-a-response", "v1", 1, "paid"))
    result = check_claim(REPLY_CLAIM, citation, "matter-a", registry)
    require(result["decision"] == SUPPORTED, f"decision {result['decision']}: {result['reason']}")
    return f"{result['decision']} ({result['reason']})"


def client_scope() -> str:
    from vaidh.core.registry import Registry
    from vaidh.search.client_files import client_file_search, scope_check

    registry = Registry.load()
    for matter_id, other in (("matter-a", "matter-b"), ("matter-b", "matter-a")):
        check = scope_check(registry, client_file_search(registry, matter_id, INVOICE_QUESTION), other)
        require(check["passed"], f"{matter_id}'s answer contains {other}'s text")
    return "Client A and Client B answers contain only their own files"


CHECKS: tuple[tuple[str, Callable[[], str], str], ...] = (
    ("Python 3.11+", python_version, "install Python 3.11 with: uv python install 3.11"),
    ("imports", imports, "run: uv sync"),
    (
        "Tesseract eng+hin",
        tesseract,
        "install Tesseract with Hindi data, or set TESSERACT_CMD to the full path of tesseract(.exe)",
    ),
    ("spaCy model", spacy_model, "run: uv run python -m spacy download en_core_web_sm"),
    ("required artifacts", artifacts, f"build them: {PREPARE}; trained models come with the submission"),
    ("read_page", page_reading, "check the Tesseract line above; data/raw_pdfs/ must hold the supplied PDFs"),
    ("hybrid search", hybrid_search, "rebuild the indexes: uv run python -m scripts.build_indexes"),
    ("claim check", claim_check, "the NLI model downloads on first use; check the network, then retry"),
    ("client scope", client_scope, "a client's answer showed another client's text; do not use the app"),
)


def main() -> None:
    failures = 0
    for name, check, hint in CHECKS:
        try:
            print(f"PASS  {name}: {check()}", flush=True)
        except Exception as error:
            failures += 1
            detail = error if isinstance(error, CheckFailed) else f"{type(error).__name__}: {error}"
            print(f"FAIL  {name}: {detail}\n      hint: {hint}", flush=True)
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
