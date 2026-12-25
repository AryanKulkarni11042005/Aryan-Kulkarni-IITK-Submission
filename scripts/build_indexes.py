import json
import time
from collections.abc import Callable

from vaidh.ingest.pdf_text import ROOT
from vaidh.search.answer import passage_sentences
from vaidh.search.dense import DenseIndex
from vaidh.search.passages import load_passages
from vaidh.search.sentence_vectors import build_sentence_vectors
from vaidh.search.sparse import SparseIndex

CORPUS = ROOT / "data" / "clean_corpus" / "documents.jsonl"


def record_word_counts() -> dict[str, int]:
    with open(CORPUS, encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    return {record["document_id"]: record["word_count"] for record in records}


def timed_build(build: Callable[[], SparseIndex | DenseIndex]) -> tuple[SparseIndex | DenseIndex, float]:
    start = time.perf_counter()
    index = build()
    index.save()
    return index, time.perf_counter() - start


def print_coverage(name: str, index: SparseIndex | DenseIndex, seconds: float, word_counts: dict[str, int]) -> None:
    by_id = {passage["passage_id"]: passage for passage in load_passages()}
    documents = {by_id[passage_id]["document_id"] for passage_id in index.ids}
    print(name)
    print(f"  records covered: {len(documents)}")
    print(f"  words covered:   {sum(word_counts[d] for d in documents):,}")
    print(f"  passages:        {len(index.ids):,}")
    print(f"  build time:      {seconds:.1f} s")


def main() -> None:
    passages = load_passages()
    word_counts = record_word_counts()
    sparse, sparse_seconds = timed_build(lambda: SparseIndex(passages))
    print_coverage("sparse (BM25)", sparse, sparse_seconds, word_counts)
    dense, dense_seconds = timed_build(lambda: DenseIndex.build(passages))
    print_coverage("dense (bge-small-en-v1.5)", dense, dense_seconds, word_counts)
    start = time.perf_counter()
    build_sentence_vectors(passages, passage_sentences)
    print(f"sentence vectors for answers: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
