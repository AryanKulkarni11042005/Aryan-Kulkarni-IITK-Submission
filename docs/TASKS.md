# Vaidh – remaining work

## 0. Finish open prompts (status: done – NER was already finished; petition question, answer.py, Search tab and Q10 in eval_search added)
If the Task 2 part 2 work (petition question, answer.py, search tab, Q10 in eval) or NER (entities.py, eval_entities.py, Tab 1 "Extracted details") is not finished, finish it first.
Show me: new eval tables incl. Q10, the petition question + trigger sentences, one full answer, 3 misleading-match candidates, entities for petition and response v1.

## 1. Task 4b – meeting role model (status: done – lr 5e-5 epoch 3 chosen by dev macro-F1 0.8365; public_eval macro-F1 initial 0.0196, fine-tuned 0.8404)
- Model: distilroberta-base with a fresh 12-label head, labels in label_schema.json id order.
- Input per span (context strategy, fixed for both models): previous 2 spans, then the target span marked, then next 2 spans, each as "Speaker: text", truncated to 256 tokens keeping the target whole.
- Data: train.jsonl for training, dev.jsonl only for choosing lr from {2e-5, 5e-5} and the epoch (max 4) by dev macro-F1, public_eval.jsonl only for final scoring. Assert client_a_meeting (and every public_eval meeting) is absent from train and dev. Never use split, origin or original_turn_id as features.
- Initial model = the same architecture and input rules with the untrained head, evaluated as-is on public_eval.
- Device: mps if available for training, cpu in the app.
- Outputs: artifacts/models/meeting_roles/ (final checkpoint), logs/meeting_training.log (per-epoch loss, dev macro-F1), reports/meeting_eval.json (macro-F1, per-class precision/recall/F1/support in label order, F1 = 0 when undefined, for initial and fine-tuned), predictions/meeting_public_eval_{initial,finetuned}.jsonl (meeting_id, span_id, gold, pred).
- Commands: scripts/train_meeting_roles.py, scripts/eval_meeting_roles.py.
Show me: both macro-F1 values, the per-class table, the 3 most common confusions with one example span each.

## 2. Task 4a – comparison and claim checking (status: done – compare.py, claims.py, nli.py, eval_claims.py; 9/9 claims, false acceptance 0; NLI direction labels added to limiting evidence)
vaidh/review/compare.py
- For a matter, take the petition and the ACTIVE reply version (via the registry). Find payment sentences (paid / received / payment), with page and offsets.
- Per document: status ("fully paid" for fully / in full / entire; "partially paid" for only / partial / balance / not been fully paid; else "not stated"), amount (an AMOUNT entity inside that sentence), payment date (a DATE entity inside the same payment sentence only, else the string "missing"; never an invoice, due or other date).
- Each value carries a Citation and a speaker label (Petitioner / Respondent, from which document it came), with the note "party assertion, not a finding".
- disagreements: list the fields where the documents differ.
vaidh/review/claims.py
- check_claim(claim_text, cited_evidence, matter_id) -> {decision: supported | unsupported | needs_review, reason}.
- Steps in order: (1) permission: evidence not visible to the matter → unsupported, "cited evidence is not accessible to this matter", reveal nothing from it; (2) load the exact cited text by version/offsets (corpus evidence: documents.jsonl offsets + text_sha256 check); (3) amounts and dates in the claim must appear in the evidence with the same value, a conflict → unsupported naming the conflict; (4) attribution: a claim framed as a party's assertion ("asserts", "says", "states", "the reply says") is supported by that party's own statement; a claim stated as established fact ("was paid", "the court found") backed only by a party statement or by an unrelated judgment → unsupported; (5) otherwise an NLI model (cross-encoder/nli-deberta-v3-small): entailment ≥ 0.7 → supported, contradiction ≥ 0.7 → unsupported, else needs_review.
- scripts/eval_claims.py runs C01–C09 (checker never sees reference_status; scoring is separate), prints decision, reason, expected; reports accuracy, false acceptance rate, supported accepted x/3, counts per decision, saves reports/claims_eval.json. C03 and C04 shown side by side as the counterfactual.
Show me: the comparison for matter-a with v1 active and with v2 active, the 9-claim table, the metrics.

## 3. Task 3 – reranker
3a. Pairs (STOP for my review) (status: 70 rows verified by you; family leak fixed – R071 replaces R059, R072 replaces R070 (both verified yes; R059 and R070 set to no); assert_no_family_leak in vaidh/rerank/training_data.py)
- Pick 7 train families from splits.jsonl (5 training, 2 validation, whole families). Exclusion check (code, logged): drop any document that is not split=train, any document in retrieval_reference_passages or claim_checks, and any passage sharing an 8-word sequence with any reference exact_text. Also assert no question is near-identical to a public query (token Jaccard < 0.5).
- Write at least 14 questions from real passages (≥10 training across 5 families, ≥4 validation across 2 families). Per question: 2 relevant passages, 2 hard negatives (BM25 top hits from other documents sharing rare words but a different issue), 1 easy negative. Fields: row_id, question_id, question, passage_id, document_id, case_family_id, offset_start, offset_end, passage text, label, reason, split (train/val), verified (empty).
- Save artifacts/rerank/candidate_pairs.jsonl and reports/pairs_review.csv for me to verify. STOP.
3b. After I verify (status: done – 64 verified pairs (44 train, 20 val); val MRR@5 = 1.0 in every grid cell, so the val-loss tie-break chose randneg lr 3e-5 epochs 3; Q01–Q10 passage MRR@5 hybrid 0.378, hardneg 0.487, randneg 0.458) (only rows with verified = yes are used; report counts per question/family and my checking method "read each passage in its document context")
- Base: cross-encoder/ms-marco-MiniLM-L-6-v2 fine-tuned with BCE.
- Selection on validation MRR@5 averaged over validation questions: lr {1e-5, 3e-5} × epochs {1, 2, 3}.
- Ablation (one change): config A = training negatives are the hard negatives; config B = hard negatives replaced by random negatives from other train documents, same count. Everything else fixed.
- Choose the preferred config on validation only, retrain both on all train pairs with chosen settings, freeze to artifacts/models/reranker_{hardneg,randneg}/. Logs in logs/reranker_training.log, settings in reports/reranker_settings.json. Cite Nogueira & Cho 2019 (passage reranking with BERT) and Karpukhin et al. 2020 (DPR, hard negatives) in the README.
- Evaluation: for Q01–Q10, the same hybrid pool of 20 passages (same filters, graph off), Hybrid order vs both reranked orders; Recall@5 and MRR@5 in both views; per-query and averages in reports/rerank_eval.json; predictions/rerank_scores.jsonl.
Show me: pair counts, validation grid, ablation result, the 10-query table, one query where the order changed.

## 4. Task 2 graph (status: done – 11 records, 94 nodes / 79 edges; graph on = off on Q01, Q07, Q09 in both views: date/court filters drop statute passages for Q01/Q07, Q09 already had s74 at rank 1; s56 path unsuccessful, not in the extract)
- Choose Q09 plus 2 other public cases about Contract Act sections. Select 10–15 public records: their reference documents, top hybrid documents for those queries, and statute-contract-extract (plus another statute if cited). Record the IDs in reports/graph_records.json.
- Entities: statute sections normalised as "{act}:s{number}" with an alias table (Indian Contract Act, 1872 / Contract Act → contract_act). "the Act" is linked only if exactly one Act is named in the same passage, otherwise logged as ambiguous and skipped. Case names are not merged by name similarity.
- Edges: judgment --mentions--> section (supporting passage_id + exact sentence offsets), section --text_in--> statute passage (the statute passage containing that section's heading). "mentions" only means the section is cited, not that the court agreed or that the law is unchanged.
- Graph retrieval: take sections mentioned in the query or in the top hybrid passages' documents, follow edges to statute passages, apply the same filters and client visibility, then fuse with hybrid via RRF.
- Save the graph (NetworkX, JSON) to artifacts/graph.json. Evaluate graph off vs on for the 3 cases (both views), save reports/graph_eval.json; log one unsuccessful path attempt.
Show me: graph size, one full path with supporting text, the off/on table.

## 5. Task 5 – reliability (status: done – client_files.py + scope check (A-CEDAR-741 absent from B, no A sentences), meeting files under artifacts/matters/matter-a via access.py, ResultCache keyed by (matter, document, version, sha256) with invalidation on switch, read_page failures structured, reranker fallback; precomputed sentence vectors: warm median 285.5 → 42.6 ms, 10/10 identical answers, reports/perf.json)
- Client-file search: question over visible client pages + shared library. "What is the status of invoice INV-2026-017?" in matter-a and matter-b. Assert matter-b output never contains "A-CEDAR-741" or any matter-a text.
- Meeting transcript, predictions and minutes for matter-a stored under artifacts/matters/matter-a/ and loaded only through access.py; matter-b gets "not available for this client".
- Caches keyed by (matter_id, document_id, version_id, sha256); switching the active version invalidates dependent comparisons and claim results.
- Failure handling: read_page catches open errors and a missing Tesseract and returns method "failed" with step and exception type; a missing reranker falls back to Hybrid order with a warning.
- Optimisation: precompute sentence embeddings for all passages at index build (keyed by passage_id + text_sha256) so answer.py stops embedding sentences per query. Measure before/after on the 10 public questions with hybrid search + answer: 5 repeats each, cold and warm, median and mean ms, peak RSS MiB via psutil, quality check = identical answer sentences. Also time hybrid search alone on the 10 cases over the full corpus. Save reports/perf.json with hardware info.
- Growth note in README: which measured step grows first (dense build, BM25 scoring over all passages, answer embedding), where a GPU helps (encoding, reranker, NLI) and where it does not (BM25).
Show me: both invoice answers, the perf table, the failure output.

## 6. Task 4b minutes (status: done – vaidh/review/minutes.py, scripts/make_minutes.py; matter-a minutes in artifacts/matters/matter-a/minutes.json; 11 actions: 7 with a stated owner, 2 with a deadline (10 and 11 April 2026), the rest "not stated"; matter-b: not available)
- Minutes for matter-a from fine-tuned predictions: key statements (FACT, LEGAL_REFERENCE, LEGAL_INTERPRETATION), decisions, required documents (DOCUMENT_STATUS), pending actions, risks, dates (SCHEDULED_EVENT, DEADLINE), open questions, recommendations.
- Owner only if the span names one or the speaker says "I will / I'll"; deadline only if a date or deadline is stated in that span or a linked DEADLINE span; otherwise "not stated".
- Later spans with cancel/revise cues (cancel, no longer, instead, scrap, drop, revised) mark the earlier matching item (shared key words) as superseded or cancelled and show the replacement. RECOMMENDATION spans never become actions.
- Every item links span_id, turn_id and offsets into the transcript.
Show me: the minutes for client_a_meeting.

## 7. UI (status: done – Tabs 2–5 built; AppTest for matter-a and matter-b: no exceptions, every button checked, canary check passes both ways, matter-b sees no meeting)
- Tab 3: pairs table, settings, logs, validation grid, chosen model, 10-query table, side-by-side result order for a chosen query (Hybrid vs reranked with scores).
- Tab 4: documents and comparison table (clickable values opening sentence + page), version switch effect, claims table, then meeting roles (span, predicted role, context) and minutes beside Client A's documents; matter-b sees no meeting.
- Tab 2: graph off/on toggle, path view with supporting text, graph eval table.
- Tab 5: client-file question box, perf table, failure demo (upload a deliberately corrupt file, show message + failed step), client-switch check (runs the INV-2026-017 question for both clients and shows the canary check), growth note.

## 8. Deliverables (status: done – README rewritten with all 20 commands and timings; reports/technical_report.md (917 words); docs/handwritten_drafts.md; scripts/make_submission_zip.py tested (521 MiB, no .venv/.git/.github/__pycache__); the .sh version was replaced for Windows)
- README complete: install, data placement, every build/train/eval command in order with timing, reproduce both rerankers and the meeting model, rerun all evaluations and the ablation, reset the demo, assumptions, limitations, unfinished work, libraries, AI assistance.
- reports/technical_report.md (max 2 pages when printed): problem, approach per task, key numbers, limitations.
- docs/handwritten_drafts.md: a 2–4 line draft for each of the 10 questions on page 12, each citing a file/function and an artifact (source ID, row, log line or prediction) with the real values from the reports.
- A script scripts/make_submission_zip.sh that zips the repo without .venv, .git and __pycache__ but with artifacts/, logs/, predictions/, reports/.
Show me: the handwritten drafts.
