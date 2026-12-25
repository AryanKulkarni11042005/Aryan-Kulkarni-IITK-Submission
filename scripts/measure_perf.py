import json
import platform
import statistics
import subprocess
import sys
import time

import psutil

from scripts.eval_search import QUERIES, query_filters, read_jsonl
from vaidh.core.device import best_device
from vaidh.core.registry import Registry
from vaidh.ingest.pdf_text import ROOT
from vaidh.search.petition import derive_petition_question

REPORT = ROOT / "reports" / "perf.json"
REPEATS = 5
K = 5
VARIANTS = ("before", "after")


def public_questions() -> list[dict]:
    registry = Registry.load()
    questions = []
    for query in read_jsonl(QUERIES):
        question = query["question"]
        if query["input_type"] == "petition":
            question = derive_petition_question(registry, query["matter_id"], query["input_document_id"]).question
        questions.append({"query_id": query["query_id"], "question": question, "filters": query_filters(query)})
    return questions


def peak_rss_mib(peak: float) -> float:
    return max(peak, psutil.Process().memory_info().rss / 2**20)


def worker(variant: str, questions: list[dict]) -> dict:
    from vaidh.search import answer
    from vaidh.search.dense import get_model
    from vaidh.search.hybrid import get_index, search
    from vaidh.search.sentence_vectors import load_sentence_vectors

    answer.USE_STORED_VECTORS = variant == "after"
    start = time.perf_counter()
    get_index("sparse"), get_index("dense"), get_model()
    if answer.USE_STORED_VECTORS:
        load_sentence_vectors()
    load_ms = (time.perf_counter() - start) * 1000
    peak = peak_rss_mib(0.0)

    def timed(q: dict) -> tuple[float, list]:
        nonlocal peak
        t = time.perf_counter()
        results = search("hybrid", q["question"], q["filters"], K)
        reply = answer.answer_question(q["question"], results)
        peak = peak_rss_mib(peak)
        return (time.perf_counter() - t) * 1000, [(s["passage_id"], s["offset_start"]) for s in reply["sentences"]]

    cold = {q["query_id"]: timed(q) for q in questions}
    warm = {q["query_id"]: timed(q) for q in questions}
    search_only = {}
    for q in questions:
        t = time.perf_counter()
        search("hybrid", q["question"], q["filters"], K)
        search_only[q["query_id"]] = (time.perf_counter() - t) * 1000
    return {
        "load_ms": load_ms,
        "peak_rss_mib": peak,
        "cold_ms": {k: v[0] for k, v in cold.items()},
        "warm_ms": {k: v[0] for k, v in warm.items()},
        "answers": {k: v[1] for k, v in warm.items()},
        "search_only_ms": search_only,
    }


def run_worker(variant: str, questions: list[dict]) -> dict:
    # A fresh process per repeat, so "cold" really starts without warm OS or Python caches for this run.
    output = subprocess.run(
        [sys.executable, "-m", "scripts.measure_perf", "--worker", variant],
        input=json.dumps(questions),
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def summary(values: list[float]) -> dict:
    return {"median_ms": round(statistics.median(values), 1), "mean_ms": round(statistics.mean(values), 1)}


def summarise(runs: list[dict], questions: list[dict]) -> dict:
    ids = [q["query_id"] for q in questions]
    per_query = {q: {mode: summary([r[f"{mode}_ms"][q] for r in runs]) for mode in ("cold", "warm")} for q in ids}
    return {
        "per_query": per_query,
        "all_queries": {mode: summary([r[f"{mode}_ms"][q] for r in runs for q in ids]) for mode in ("cold", "warm")},
        "load": summary([r["load_ms"] for r in runs]),
        "peak_rss_mib": round(max(r["peak_rss_mib"] for r in runs), 1),
        "search_only": summary([r["search_only_ms"][q] for r in runs for q in ids]),
    }


def hardware() -> dict:
    import torch

    return {
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "cpu_count": psutil.cpu_count(),
        "memory_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_for_search": best_device(),
    }


def print_table(results: dict) -> None:
    print(
        f"{'variant':<8}{'cold median':>13}{'cold mean':>11}{'warm median':>13}{'warm mean':>11}"
        f"{'load':>9}{'peak MiB':>10}"
    )
    for variant, s in results.items():
        a = s["all_queries"]
        print(
            f"{variant:<8}{a['cold']['median_ms']:>13}{a['cold']['mean_ms']:>11}{a['warm']['median_ms']:>13}"
            f"{a['warm']['mean_ms']:>11}{s['load']['median_ms']:>9}{s['peak_rss_mib']:>10}"
        )
    print(f"hybrid search alone (after, warm): {results['after']['search_only']}")


def main() -> None:
    questions = public_questions()
    runs = {v: [run_worker(v, questions) for _ in range(REPEATS)] for v in VARIANTS}
    same = {
        q["query_id"]: all(
            r["answers"][q["query_id"]] == runs["before"][0]["answers"][q["query_id"]]
            for v in VARIANTS
            for r in runs[v]
        )
        for q in questions
    }
    results = {v: summarise(runs[v], questions) for v in VARIANTS}
    print_table(results)
    print(f"identical answer sentences before/after: {sum(same.values())}/{len(same)}")
    REPORT.write_text(
        json.dumps(
            {
                "setup": f"hybrid search (k={K}) + extractive answer, 10 public questions, "
                f"{REPEATS} fresh processes per variant; "
                "cold = first run of each question in a process after models load, warm = second run",
                "before": "answer.py embeds every candidate sentence per query",
                "after": "answer.py reads sentence vectors precomputed at index build "
                "(keyed by passage_id + text sha256)",
                "hardware": hardware(),
                "results": results,
                "identical_answers": same,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(sys.argv[2], json.loads(sys.stdin.read()))))
    else:
        main()
