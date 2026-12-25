# Drafts for the ten handwritten answers (assignment page 12)

Values are copied from the reports and logs named in each answer. Copy by hand; 2–4 lines each.

**1. PDF, page, source phrase, extracted text, check.**
`data/raw_pdfs/controlled_ocr_hi_scan.pdf` p1 (image-only, so `read_page` in `vaidh/ingest/extract.py` used OCR).
Source "OCR-2026-004" was read as "000२-2026-004"; the amounts and "नहीं" were correct. CER is 1.30% (4/307), but
the critical-string check in `scripts/eval_ocr.py` lists `OCR-2026-004` as missing (`reports/ocr_eval.json`), so the low CER doesn't hide the error.

**2. Duplicate and the original payment sentence.**
`statute_contract_source_hi.pdf` and `…_hi_duplicate.pdf` both hash to sha256 `99f550c8…2b74e`, so the decision is
"duplicate", stored as an alias of `statute-contract-source-hi` (`Registry.register_upload`, `scripts/check_registry.py`).
`Citation(matter-a-response, v1, p1, 307–360)` still opens "INR 480,000 was paid on 28 March 2026" after v2 is
selected; `Registry.resolve` returns `newer_version: v2`.

**3. One query: Sparse, Dense, Hybrid first documents.**
Q04: Sparse `sc-ab2a746e4d3deaf9`, Dense and Hybrid `sc-efbf193a24e75f12` (`reports/search_eval.json`, document level).
Sparse is won by a judgment sharing the words arbitration, certificate, claims, payment and settled, but it is about discharge by performance;
dense matches the meaning. Indexed: 244 records, 1,000,000 words, 5,909 passages (`scripts/build_indexes.py`).

**4. Graph path and scores with links off/on.**
`sc-26aa2adfaf277f30` (Maula Bux) mentions `contract_act:s74` in `::0006` offsets 6282–6799 → `text_in` →
`statute-contract-extract::0014` (heading at 11960–12030), from `vaidh/search/graph.py` / `artifacts/graph.json`.
Average over Q01, Q07, Q09, off = on: passage R@5 1.00, MRR@5 0.48; document R@5 1.00, MRR@5 0.75
(`reports/graph_eval.json`). The scores didn't change: court and date filters drop statute passages for Q01 and Q07, s56 isn't in the extract, and Q09 already had s74 at rank 1.

**5. One hard-negative row.**
R003 (RT01, "standard of skill … doctor … negligent"): `sc-c73270211798ec6e::0003`, Prabhakaran v State of Kerala,
label 0. Reason: "BM25 rank 16; shares key terms negligence, negligent". It is about s304A criminal negligence, not
the medical standard of care. `eligible_passages` in `scripts/rerank_exclusions.py` drops non-train documents (1,029) and reference 8-grams (13);
`assert_not_near_public` caps Jaccard with public queries at < 0.5 (max 0.176).

**6. Two ablation runs and one change.**
`reranker_hardneg` vs `reranker_randneg` (`scripts/train_reranker.py`). The one change: each hard negative is replaced by a random
train-document passage, same count. Q01–Q10 passage view (`reports/rerank_eval.json`): hardneg R@5 0.70 / MRR@5
0.49; randneg 0.70 / 0.46 (hybrid 0.60 / 0.38). Q02: `sc-7e4e483983b04ca5::0017` is at rank 9 hybrid, 1 hardneg,
2 randneg (`predictions/rerank_scores.jsonl`).

**7. The fixed 28 March statement.**
C03 (reply v1): supported, entailment 0.99. C04 (reply v2): unsupported, "claim date 28 March 2026 conflicts with
evidence date 30 March 2026" (`check_claim` → `value_conflict` in `vaidh/review/claims.py`, `reports/claims_eval.json`).
The petition's date is `payment_date = "missing"` (`MISSING` in `vaidh/review/compare.py`), and it has no citation.

**8. Fine-tuning, context and minutes handling.**
public_eval macro-F1 rose from 0.0196 (untrained head) to 0.8404 (`reports/meeting_eval.json`). Context: S018 "by 10 April 2026."
only makes sense after S017 ("I will collect the bank statement entries…"). It is predicted DEADLINE, so
`vaidh/review/minutes.py` attaches it as S017's deadline. S033 gets owner and deadline "not stated". A later cancel/revise span
would mark the earlier item cancelled or superseded (`apply_changes`); `artifacts/matters/matter-a/minutes.json`.

**9. A's reply date and old citation, then B's invoice answer.**
With v2 active, A's reply date is 30 March 2026; the v1 citation (307–360) still shows 28 March 2026 and warns that v2
exists. For B, "What is the status of invoice INV-2026-017?" returns "INR 160,000 was paid on 7 April 2026 and
INR 320,000 remains unpaid" (matter-b-note 295–391). `can_see`/`visible_versions` in `vaidh/core/access.py`; `scope_check` passed and
A-CEDAR-741 is absent (`reports/reliability.json`).

**10. Optimisation.**
Sentence vectors precomputed at index build (`vaidh/search/sentence_vectors.py`) instead of encoding per query.
Warm median dropped from 285.5 to 42.6 ms and peak RSS from 941 to 729 MiB, over 5 fresh processes × 10 questions
(`reports/perf.json`). Quality check: 10/10 identical answer sentences. I kept it: about 6× faster for a 56 MB file and 157 s more build time.
