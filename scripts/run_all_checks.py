import json
import os
import subprocess
import sys
import time

from vaidh.ingest.pdf_text import ROOT

REPORTS = ROOT / "reports"
# Order matters: make_minutes reads the meeting stored by store_matter_meeting, eval_graph reads build_graph's graph.
CHECKS = (
    "eval_ocr",
    "check_registry",
    "eval_entities",
    "eval_search",
    "eval_meeting_roles",
    "store_matter_meeting",
    "make_minutes",
    "eval_claims",
    "eval_reranker",
    "build_graph",
    "eval_graph",
    "check_reliability",
    "check_gold_isolation",
)
# Timings change from run to run, so the performance measurement only runs when asked for.
PERF = "measure_perf"
# The recorded outputs were made on the CPU; MPS or CUDA change reranker scores in the 4th decimal.
CHECK_ENV = {**os.environ, "VAIDH_DEVICE": os.environ.get("VAIDH_DEVICE", "cpu")}


def run(name: str) -> tuple[bool, float, str]:
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-m", f"scripts.{name}"],
        cwd=ROOT,
        env=CHECK_ENV,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.returncode == 0, time.perf_counter() - start, (result.stdout + result.stderr)[-1500:]


def report(name: str) -> dict | list:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def pair(row: dict) -> str:
    return f"R@5 {row['recall_at_5']:.2f} / MRR@5 {row['mrr_at_5']:.3f}"


def headlines() -> list[tuple[str, str]]:
    ocr = {r["document_id"]: r for r in report("ocr_eval.json")}
    search = report("search_eval.json")
    rerank = report("rerank_eval.json")["averages"]
    graph = report("graph_eval.json")["results"]
    meeting = report("meeting_eval.json")
    claims = report("claims_eval.json")["metrics"]
    reliability = report("reliability.json")
    scope = reliability["invoice_question"]["scope_checks"]
    rows = [
        (f"OCR CER {d}", f"{r['cer'] * 100:.2f}%, missing critical: {r['missing_critical'] or 'none'}")
        for d, r in ocr.items()
    ]
    for view in ("document_level", "passage_level"):
        for method, row in search[view]["averages"].items():
            rows.append((f"Search {view.replace('_', '-')} {method}", pair(row)))
    for view in ("passage", "document"):
        for order, row in rerank[view].items():
            rows.append((f"Rerank {view} {order}", pair(row)))
    for query_id, views in graph.items():
        row = views["passage"]
        rows.append(
            (f"Graph {query_id} passage MRR@5", f"off {row['off']['mrr_at_5']:.2f} / on {row['on']['mrr_at_5']:.2f}")
        )
    rows += [
        (
            "Meeting macro-F1",
            f"initial {meeting['initial']['macro_f1']:.4f} -> fine-tuned {meeting['finetuned']['macro_f1']:.4f}",
        ),
        ("Claims", f"accuracy {claims['accuracy']:.2f}, false acceptance {claims['false_acceptance_rate']:.2f}"),
        ("Client scope checks", ", ".join(f"{m} {'pass' if c['passed'] else 'FAIL'}" for m, c in scope.items())),
        ("Cache entries removed on version switch", str(reliability["cache"]["removed_on_switch"])),
    ]
    return rows


def main() -> None:
    names = [*CHECKS, PERF] if "--perf" in sys.argv else list(CHECKS)
    failed = []
    for name in names:
        ok, seconds, tail = run(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name:<22}{seconds:>7.1f} s", flush=True)
        if not ok:
            failed.append(name)
            print(tail)
    print()
    width = max(len(label) for label, _ in headlines())
    for label, value in headlines():
        print(f"{label:<{width}}  {value}")
    if failed:
        sys.exit(f"\n{len(failed)} check(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
