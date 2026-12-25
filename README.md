# Vaidh

Aryan Kulkarni 

Email: aryankulkarni1104@gmail.com


Vaidh is a local Streamlit app for lawyers working on two client matters (Client A, `matter-a`, and Client B,
`matter-b`) against a shared library of public law. It has one tab per assignment task: documents, search,
reranker, review (comparison, claims, meeting roles and minutes) and reliability.

## Requirements

- macOS, Linux or Windows; Python 3.11; [uv](https://docs.astral.sh/uv/). Everything was built and measured on
  macOS. The Windows support (paths, file encodings, Tesseract lookup, the zip script) is written in but has not
  been run on a Windows machine.
- Tesseract with the `eng` and `hin` language data. uv installs only the Python wrapper (pytesseract), not
  Tesseract itself. Vaidh looks for it in this order: the `TESSERACT_CMD` environment variable, `tesseract` on the
  `PATH`, then `C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows.
- No GPU is needed. `vaidh/core/device.py` picks CUDA, then MPS, then CPU. The recorded results were made on an
  8 GB arm64 Mac with 8 cores: search, answers, NLI and the rerankers on CPU, meeting-role training on MPS.
  On MPS or CUDA the reranker scores differ in the 4th decimal; set `VAIDH_DEVICE=cpu` to reproduce the recorded
  files exactly (`scripts/run_all_checks.py` does this by default).
- Disk: about 1.5 GB for the Python environment, about 600 MB for `artifacts/`, and about 1 GB for the four
  Hugging Face models, which download on first use.

## Setup

**1. Install uv and Tesseract.**

macOS:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
brew install tesseract tesseract-lang
```

Linux (Debian or Ubuntu):

```
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin
```

Windows (PowerShell):

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
winget install UB-Mannheim.TesseractOCR
```

On Windows, choose Hindi under "Additional language data" in the Tesseract installer. If you skipped it, download
`hin.traineddata` from https://github.com/tesseract-ocr/tessdata into `C:\Program Files\Tesseract-OCR\tessdata\`.
Open a new terminal after installing so `uv` is on the `PATH`.

**2. Install Python 3.11, the dependencies and the spaCy model** (the same on every system; a few minutes, about
1.5 GB to download):

```
uv python install 3.11
uv sync
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

The spaCy English model (`en_core_web_sm` 3.8.0, for spaCy 3.8) is not in `uv.lock`, so install it again after any
later `uv sync`, which removes packages that are not in the lockfile.

**3. Put the student pack's `data/` folder at the repository root**, unchanged. Nothing in the code writes to `data/`.

**4. Check the installation** (about 15 s; the first run also downloads the models):

```
uv run python -m scripts.smoke_test
```

It prints PASS or FAIL for: Python version, imports, Tesseract with `eng` and `hin`, the spaCy model, the required
artifacts, one `read_page` on a scanned page, one hybrid search, one claim check and the client-scope check.
Every FAIL line has a hint. If the artifacts are missing, run steps 1, 5 and 16 of the table below.

**5. Run the app:**

```
uv run streamlit run app.py
```

## Using the app

Pick the client in the sidebar. Every tab reads only that client's files plus the shared library. The sidebar also
lists the active version of each visible document.

- **1 · Documents.** Under "Page extraction", choose a page: the page image is on the left and the extracted text on
  the right, with a banner saying whether it was read from the PDF text or with OCR, and why. Under "Extracted
  details", choose a page and click an amount, date, law reference, reference ID or name to see it highlighted in its
  sentence with the page and offsets. Below are the OCR evaluation table; the document registry, where you upload a
  PDF ("Register upload", optionally as a corrected copy) and run the Hindi duplicate check; "Versions and old
  citations", where Client A chooses the active reply version, creates a citation to the v1 payment sentence and
  opens it; and the legal corpus, with coverage numbers and every passage.
- **2 · Search.** Type a question, or choose "Derive from the client's petition". Choose the method (sparse, dense
  or hybrid), whether to show one passage per judgment, whether to follow graph links, and the filters (court,
  decided on or before, document type), then click "Search". You get the answer with numbered citations, the
  limiting evidence with its supports / against / unclear labels, the graph paths used (if the graph is on) and the
  retrieved passages. Below are the filter examples and the graph evaluation table.
- **3 · Reranker.** Shows the training pairs, the chosen settings with the validation grid and ablation, the
  Q01–Q10 table (hybrid against both rerankers), and the stored order for one public question side by side. Under
  "Live rerank", type a question and click "Rerank" to rerank its top 20 hybrid passages.
- **4 · Review.** "Documents and comparison" shows the status, amount and payment date stated by each party, each
  with an "open" button for its source sentence. For Client A, switching the active reply version reruns the
  comparison and shows how many cached results were invalidated. Below are the C01–C09 claim report, "Check a claim"
  (type a claim, pick a cited sentence, click "Check claim"), and Client A's meeting roles and minutes. Client B
  sees "not available for this client" for the meeting.
- **5 · Reliability.** Ask a question over the client's own files ("Ask"); see the performance table; try the failure
  demo (upload a corrupt file and click "Read page 1", or "Simulate a missing reranker"); and click "Run the invoice
  question for both clients" to see the client-switch check as pass/fail counts only. The growth note is at the end.

## Results at a glance

`uv run python -m scripts.run_all_checks` reruns every evaluation (about 2 minutes) and prints these numbers.

| Task | Measure | Result |
| --- | --- | --- |
| 1 | OCR CER, English / Hindi scan | 0.00% / 1.30% (Hindi misses `OCR-2026-004`) |
| 1 | Corpus covered | 244 records, 1,000,000 words, 5,909 passages |
| 2 | Hybrid Recall@5 / MRR@5, document level | 1.00 / 0.85 |
| 2 | Hybrid Recall@5 / MRR@5, passage level | 0.60 / 0.38 |
| 2 | Graph off / on, passage MRR@5 (Q01, Q07, Q09) | 0.20 / 0.20, 0.25 / 0.25, 1.00 / 1.00 |
| 3 | Passage Recall@5 / MRR@5: hybrid, hard negatives, random negatives | 0.60 / 0.38, 0.70 / 0.49, 0.70 / 0.46 |
| 4a | Claim checks | 9/9 correct, false acceptance 0 |
| 4b | Meeting roles, public_eval macro-F1 | 0.0196 initial, 0.8404 fine-tuned |
| 5 | Client scope check, both directions | pass |
| 5 | Warm median per question, before / after precomputed vectors | 285.5 ms / 42.6 ms |

Each task section below has the full tables and how they were measured.

## Build, train and evaluate

Run these in order from the repository root. Times are wall-clock on the machine above. A copy of the submission
already contains every output, so you only need these to rebuild or check.

| # | Command | Time | Writes |
| --- | --- | --- | --- |
| 1 | `uv run python -m scripts.build_passages` | under 1 s | `artifacts/passages.jsonl` (5,909 passages) |
| 2 | `uv run python -m scripts.eval_ocr` | 2 s | `reports/ocr_eval.json` |
| 3 | `uv run python -m scripts.check_registry` | under 1 s | nothing; prints duplicate, revision and visibility checks |
| 4 | `uv run python -m scripts.eval_entities` | 3 s | `reports/entities.json` (and `reports/entity_check.json` if missing) |
| 5 | `uv run python -m scripts.build_indexes` | 5.5 min (BM25 0.4 s, dense 163 s, sentence vectors 157 s) | `artifacts/sparse_index.pkl`, `dense_*`, `sentence_*` |
| 6 | `uv run python -m scripts.eval_search` | 8 s | `reports/search_eval.json` |
| 7 | `uv run python -m scripts.train_meeting_roles` | about 20 min on MPS (8 epochs × 135–148 s) | `artifacts/models/meeting_roles/`, `logs/meeting_training.log` |
| 8 | `uv run python -m scripts.eval_meeting_roles` | 15 s | `reports/meeting_eval.json`, `predictions/meeting_public_eval_*.jsonl` |
| 9 | `uv run python -m scripts.store_matter_meeting` | 5 s | `artifacts/matters/matter-a/meeting_*` |
| 10 | `uv run python -m scripts.make_minutes` | 1 s | `artifacts/matters/matter-a/minutes.json` |
| 11 | `uv run python -m scripts.eval_claims` | 7 s | `reports/claims_eval.json` |
| 12 | `uv run python -m scripts.build_rerank_pairs` | a few seconds | `reports/pairs_review.csv`, `artifacts/rerank/candidate_pairs.jsonl` (refuses to overwrite verified rows without `--force`) |
| 13 | `uv run streamlit run scripts/review_pairs_ui.py` | manual | fills the `verified` column of `reports/pairs_review.csv` |
| 14 | `uv run python -m scripts.train_reranker` | 2 min on CPU | `artifacts/models/reranker_{hardneg,randneg}/`, `reports/reranker_settings.json`, `logs/reranker_training.log` |
| 15 | `uv run python -m scripts.eval_reranker` | 15 s | `reports/rerank_eval.json`, `predictions/rerank_scores.jsonl` |
| 16 | `uv run python -m scripts.build_graph` | 5 s | `artifacts/graph.json`, `reports/graph_records.json`, `logs/graph.log` |
| 17 | `uv run python -m scripts.eval_graph` | 6 s | `reports/graph_eval.json` |
| 18 | `uv run python -m scripts.check_reliability` | 8 s | `reports/reliability.json` |
| 19 | `uv run python -m scripts.measure_perf` | a few minutes (10 fresh processes) | `reports/perf.json` |
| 20 | `uv run python -m scripts.check_gold_isolation` | under 1 s | nothing; fails if app code names a reference or gold file |
| 21 | `uv run python -m scripts.smoke_test` | 15 s | nothing; PASS/FAIL per installation check |
| 22 | `uv run python -m scripts.run_all_checks` | about 2 min | reruns steps 2–4, 6, 8–11 and 15–18, 20; add `--perf` to include step 19 |
| 23 | `uv run python -m scripts.make_submission_zip` | about 1 min | `vaidh_submission.zip` (no `.venv`, `.git`, `.github` or bytecode caches) |

Steps 12–13 are needed only to rebuild the training pairs; the verified `reports/pairs_review.csv` is included.
`scripts/replace_leaked_pairs.py` was a one-off fix that appended R071 and R072; it does nothing on the current CSV.
On Windows, run `streamlit` and the scripts the same way in PowerShell; the commands are identical.

**Reproduce the models.** The meeting model: step 7 (dev selection) then step 8. Both rerankers and the ablation:
step 14 runs the grid for both configurations, picks the settings on validation, retrains both and saves them;
step 15 reruns the Q01–Q10 evaluation. Seeds are fixed (13). The recorded rerankers were trained on CPU; on a machine
with MPS or CUDA, run `VAIDH_DEVICE=cpu uv run python -m scripts.train_reranker` (PowerShell:
`$env:VAIDH_DEVICE="cpu"; uv run python -m scripts.train_reranker`) to repeat them exactly. MPS training of the
meeting model can differ slightly between runs.

**Rerun all evaluations** without retraining: step 22. Every report, prediction, `artifacts/graph.json` and the
stored meeting files come out identical; only the timing fields (`latency_ms`, `reports/perf.json`) and log
timestamps change.

## Reset the demo

- Delete `artifacts/uploads/` and `artifacts/failure_demo/` to remove uploaded files.
- Registry state (uploads, active versions, the stored citation) and cached comparisons and claim results live only
  in the browser session. Reload the page or restart Streamlit to start again from `data/document_manifest.json`.
- Cached page text and images are cleared by restarting Streamlit, or with "Clear cache" in the Streamlit menu.
- `reports/pairs_review.before_leak_fix.csv` and `reports/pairs_review.original.csv` are backups of the pair review
  CSV; they are not read by any script.

## Task 1 – Documents

### Native text or OCR

`vaidh/ingest/extract.py` `read_page` always tries native text (PyMuPDF) first.
`ocr_reason` in `vaidh/ingest/pdf_text.py` decides whether to switch to OCR, for both languages:

- Native text under 20 characters → OCR (empty or image-only page).
- Hindi only: if more than 2% (`HINDI_BAD_START_THRESHOLD = 0.02`) of words start with a Devanagari vowel sign
  or halant (U+093E–U+094D), the native text is treated as broken and the page is OCR'd. A real Hindi word cannot
  start with one of these signs; broken font mappings produce them.
- If OCR also returns no text, the page is returned with `method = "failed"` and a reason. A PDF that cannot be
  opened or a missing Tesseract also gives `method = "failed"`, with `failed_step` and `error_type` (Task 5).

On `data/raw_pdfs/statute_contract_source_hi.pdf` page 2, the native text scores 0.064 (it reads `िह करार`
instead of `वह करार`) and the OCR text scores 0.000, so the page is OCR'd. The threshold was set from this one page.

OCR uses Tesseract at 300 DPI, with `eng` for English and `hin+eng` for Hindi, because Hindi pages still contain
Latin codes.

### OCR evaluation

`scripts/eval_ocr.py` compares `read_page` output with `data/references/ocr_ground_truth.jsonl`.
Normalisation: runs of whitespace are collapsed to one space and the ends stripped. There is no Unicode
normalisation and no case or punctuation change. CER = Levenshtein edits / reference length (`vaidh/core/metrics.py`).

| Document | Method | Edits / reference length | CER | Missing critical strings |
| --- | --- | --- | --- | --- |
| `controlled-ocr-en` | ocr | 0 / 318 | 0.00% | none |
| `controlled-ocr-hi` | ocr | 4 / 307 | 1.30% | `OCR-2026-004` |

All 4 Hindi errors are in the invoice code, which Tesseract reads as `000२-2026-004`. The amounts and `नहीं` are
correct. Because a low CER can hide an error in exactly the value that matters, the script also checks critical
strings (amounts, invoice code, the negation) and reports any that are in the reference but missing from the output.

### Chunking

`vaidh/ingest/chunking.py`, run by `scripts/build_passages.py`. The supplied text is never edited; passages are
offsets into it.

- Paragraphs are split on blank lines, and passages are aligned to paragraphs so they keep the court's own structure.
- Consecutive paragraphs are packed up to about 200 words (`TARGET_WORDS`). That fits within the input limit of
  common embedding and reranker models, and keeps each passage short enough to cite.
- Bounds are 20–300 words (`MIN_WORDS`, `MAX_WORDS`). Paragraphs over 300 words are split at sentence ends, then at
  `"; "` or line breaks, then at word boundaries every 200 words. Passages under 20 words are merged into a
  neighbour. If the merge would go over 300 words, the two are re-split at sentence ends and repacked.
- Statute passages are split at `page_map` boundaries, so each lies within one PDF page and its `pdf_page` is
  correct for citations.
- Passages do not overlap.
- The script asserts that `document["text"][offset_start:offset_end] == passage["text"]` for every passage, that all
  244 records are covered, that the size bounds hold, and that every statute passage lies inside one `page_map` range.

Result: 244 records, 1,000,000 words, 5,909 passages (5,879 judgment, 30 statute), 20 / 179 / 300 words
min / median / max. Passage words sum to the same 1,000,000.

### Document registry and client separation

`vaidh/core/registry.py` loads `data/document_manifest.json` and checks every file's SHA-256 against the manifest.

- Duplicates are detected by comparing file bytes (SHA-256), never by re-extracting text. A duplicate is stored as
  an alias of the existing version. The Hindi duplicate PDF has the same hash as the original and becomes an alias,
  not a second document.
- A new version must be declared by the uploader ("This is a corrected copy of…"), and only the document's owner can
  add one. A new version is not active until it is selected.
- A citation names a document, version, page and offsets, and always opens the version it was made from.
  If a newer version is active, it says so. Client A's reply citation keeps showing 28 March 2026 from v1 and warns
  that v2 exists.
- `vaidh/core/access.py` decides visibility: a matter sees `shared` documents and its own. The UI gets documents
  through `visible_versions`. `resolve` raises `PermissionError` for another client's document. Duplicate matching
  and alias lists are limited to what the uploader can see, so they don't reveal another client's files.
- Cached page text and images in the app include the client in the cache key.

## Task 2 – Search

### Sparse, dense and hybrid

- `vaidh/search/sparse.py`: BM25 (`rank_bm25.BM25Okapi`) over the 5,909 passages, tokenised with `[^\W_]+` on
  lower-cased text, so `INV-2026-017` becomes `inv`, `2026`, `017`.
- `vaidh/search/dense.py`: `BAAI/bge-small-en-v1.5`, normalised vectors, cosine similarity; queries get the
  model's retrieval prefix.
- `vaidh/search/hybrid.py`: reciprocal rank fusion of the top 100 sparse and top 100 dense passages, `k = 60`.
- `vaidh/search/filters.py` runs before ranking, so the top k is chosen only from passages the filters allow. A
  passage with missing metadata for an active filter is excluded and counted separately (statute passages have no
  court or date).
- Indexed: 244 records, 1,000,000 words, 5,909 passages.

`scripts/eval_search.py` scores Q01–Q10 in two views (`reports/search_eval.json`). Document level dedupes results by
`document_id` before taking the top 5; passage level needs the result to cover at least half of a reference span.

| Average over Q01–Q10 | Sparse R@5 / MRR@5 | Dense R@5 / MRR@5 | Hybrid R@5 / MRR@5 |
| --- | --- | --- | --- |
| Document level | 0.95 / 0.76 | 1.00 / 0.81 | 1.00 / 0.85 |
| Passage level | 0.50 / 0.37 | 0.60 / 0.26 | 0.60 / 0.38 |

Example: for Q04 the first document is `sc-ab2a746e4d3deaf9` for sparse and `sc-efbf193a24e75f12` for dense and
hybrid. Sparse puts first a judgment that shares many words (arbitration, certificate, claims, payment, settled) but
concerns discharge by performance; the Search tab shows it under "Filter examples".

### Petition question and answers

- `vaidh/search/petition.py` derives Q10's question from the active petition of the selected client: it finds the
  trigger sentences (dispute, denial, research request) and builds the question and the client's position from them.
- `vaidh/search/answer.py` gives an extractive answer: 3–5 retrieved sentences with similarity at least 0.6, at most
  2 per passage, each cited by passage and offsets. Fewer than 3 is marked "limited"; none is "no answer".
- Sentences inside quotation marks or quote/unquote markers are labelled "quoted in judgment, not the court's own
  words" rather than dropped.
- A separate "Limiting evidence" section lists relevant sentences with cues such as no dues, full and final, accord
  and satisfaction, discharge, bar. Each is labelled supports client / against client / unclear by
  `cross-encoder/nli-deberta-v3-small` against the client's position (threshold 0.7). This is a model judgment and
  the UI says so; on the Q10 sentences two of five labels looked wrong in substance when I read them.

### Graph

- `scripts/build_graph.py` chooses 11 records for Q01, Q07 and Q09 (Contract Act sections 74 and 56): their
  reference documents, the top 6 hybrid documents per query, and the statutes they cite
  (`reports/graph_records.json`). Choosing records from reference documents happens only in this build script.
- `vaidh/search/graph.py` normalises sections as `{act}:s{number}` with an alias table (Indian Contract Act, 1872 /
  Contract Act → `contract_act`). "the Act" or a bare section number is linked only when exactly one Act is named in
  the same passage; otherwise it is logged as ambiguous and skipped (`logs/graph.log`). Case names are never merged.
- Edges: judgment `mentions` section (with the supporting passage and the exact sentence offsets) and section
  `text_in` statute passage (the passage holding the section heading). "mentions" only means the section is cited,
  not that the court agreed or that the law is unchanged.
- Retrieval takes sections named in the query or mentioned by the top 5 hybrid passages' documents, follows
  `text_in` to statute passages, applies the same filters and client visibility, and fuses with hybrid by RRF.
- Graph: 94 nodes, 79 edges (`artifacts/graph.json`). Example path: `sc-26aa2adfaf277f30` (Maula Bux) mentions
  `contract_act:s74` in "Section 74 of the Contract Act provides: When a contract has been broken…"
  (`::0006`, offsets 6282–6799) → `text_in` → `statute-contract-extract::0014`, heading "74. Compensation for breach
  of contract where penalty stipulated for.—" (offsets 11960–12030).

`scripts/eval_graph.py` (`reports/graph_eval.json`): graph off and on give the same Recall@5 and MRR@5 for all three
queries in both views (Q01 0.20 / Q07 0.25 / Q09 1.00 passage MRR@5). The scores stayed the same for two reasons
I checked: Q01 and Q07 filter on court and date, and statute passages have neither, so the three Q01 paths (s74,
s70, s73) are removed by the filters; Q09 already had the s74 passage at rank 1. Q07's path fails outright:
section 56 is not in the supplied Contract Act extract (pages 29–32, sections 70–75), logged as
"unsuccessful path: contract_act:s56 … has no text_in edge".

## Task 3 – Reranker

### Training pairs

- `scripts/rerank_exclusions.py` keeps only families whose documents are all `split = train`, drops reference and
  claim documents, and drops 13 passages that share an 8-word sequence with a reference text (4,867 passages kept).
  `assert_not_near_public` checks that no question has token Jaccard ≥ 0.5 with a public query (max 0.176).
- 14 questions (`vaidh/rerank/questions.json`): 10 training questions from 5 families and 4 validation questions from
  2 families. Each has 2 relevant passages, 2 hard negatives (top BM25 hits from other documents sharing at least 2
  hand-picked key terms) and 1 random easy negative. `scripts/build_rerank_pairs.py` writes
  `reports/pairs_review.csv`; it refuses to overwrite a CSV that already has verified rows unless given `--force`.
- I read each passage in its document context with `scripts/review_pairs_ui.py` and marked it. Only rows with
  `verified = yes` are used: 64 of 72 (44 train, 20 validation). Two validation negatives (R059, R070) came from
  families also used in training; they were replaced by R071 and R072 and set to `no`.
  `vaidh/rerank/training_data.py` asserts that no validation family appears in a training row and that no replaced
  row is used.

### Training, selection and ablation

- `scripts/train_reranker.py` fine-tunes `cross-encoder/ms-marco-MiniLM-L-6-v2` with binary cross-entropy on CPU,
  batch 8, constant learning rate, seed 13. Grid: lr {1e-5, 3e-5} × epochs {1, 2, 3}, scored by validation MRR@5
  averaged over the 4 validation questions.
- Ablation, one change: `hardneg` trains on the verified hard negatives; `randneg` replaces each hard negative with a
  random passage from another train-split document, same count. Everything else is fixed.
- Every grid cell, and the base model without fine-tuning, reached validation MRR@5 = 1.0: with 5 candidates and 2
  relevant passages per question, the validation set cannot separate the settings. The tie-break, validation BCE
  loss, chose `randneg`, lr 3e-5, 3 epochs (loss 0.316 vs 0.563 for the best `hardneg` cell). Both final models were
  then trained with those settings on all 64 verified pairs and saved to `artifacts/models/reranker_{hardneg,randneg}/`
  (`reports/reranker_settings.json`, `logs/reranker_training.log`).

### Evaluation on Q01–Q10

`scripts/eval_reranker.py` reranks the same top 20 hybrid passages (the query's filters, graph off) and scores the
top 5 (`reports/rerank_eval.json`, `predictions/rerank_scores.jsonl`).

| Average over Q01–Q10 | Hybrid | Hard negatives | Random negatives |
| --- | --- | --- | --- |
| Passage Recall@5 / MRR@5 | 0.60 / 0.38 | 0.70 / 0.49 | 0.70 / 0.46 |
| Document Recall@5 / MRR@5 | 1.00 / 0.85 | 1.00 / 0.93 | 1.00 / 0.88 |

The gain comes from few queries. For Q02, passage `sc-7e4e483983b04ca5::0017` moves from hybrid rank 9 to rank 1
(hard negatives) and rank 2 (random negatives). Q04 also improves. Q07 gets worse: both rerankers push its
reference passage out of the top 5. With 10 queries a difference of one query is 0.1 in Recall@5, so I read this
as "the rerankers help a little on this set", not as a reliable ranking of the two configurations. The
configuration preferred on validation (random negatives) is not the better one here; I kept the validation choice
because the test queries must not pick the model.

Background: cross-encoder passage reranking follows Nogueira & Cho (2019), "Passage Re-ranking with BERT"
(arXiv:1901.04085). Training with hard negatives follows Karpukhin et al. (2020), "Dense Passage Retrieval for
Open-Domain Question Answering" (EMNLP 2020).

## Task 4 – Review

### Comparison and claim checking (Task 4a)

- `vaidh/review/compare.py` takes the client's petition (or note) and the active reply version through the
  registry, finds payment sentences, and reads status, amount and payment date from inside those sentences only.
  Every value carries a citation, a speaker label and the note "party assertion, not a finding".
  For Client A with v1 active: petitioner "partially paid", INR 80,000, date "missing"; respondent "fully paid",
  INR 480,000, 28 March 2026. With v2 active the respondent's date is 30 March 2026. Status, amount and date disagree.
- `vaidh/review/claims.py` `check_claim` runs, in order: permission (another client's evidence → unsupported,
  nothing revealed), loading the exact cited text (corpus text checked by `text_sha256`), public judgment cited for a
  private payment → unsupported, amounts and dates, attribution (a party's assertion cannot support a claim stated as
  fact), then NLI (entailment ≥ 0.7 supported, contradiction ≥ 0.7 unsupported, else needs review).
- `scripts/eval_claims.py`: 9/9 decisions match the coarse expected label, false acceptance 0, supported claims
  accepted 3/3 (`reports/claims_eval.json`). C03 and C04 are the same "28 March 2026" claim: supported against v1,
  unsupported against v2 ("claim date 28 March 2026 conflicts with evidence date 30 March 2026"). The checker never
  sees the expected labels; for C07 the report withholds the other client's evidence text.

### Meeting role model (Task 4b)

- `scripts/train_meeting_roles.py` fine-tunes `distilroberta-base` with a new 12-label head. Each input is the
  previous 2 spans, the target span between `<target>` markers, and the next 2 spans, at most 256 tokens.
- Learning rate (2e-5 or 5e-5) and epoch (1–4) are chosen by dev macro-F1. The chosen run is lr 5e-5, epoch 3
  (dev macro-F1 0.8365). Settings are in `artifacts/models/meeting_roles/training_settings.json`, the run log in
  `logs/meeting_training.log`.
- `scripts/eval_meeting_roles.py` scores public_eval (10 meetings, 337 spans). Macro-F1: initial model (same
  architecture, untrained head) 0.0196, fine-tuned 0.8404. Per-class scores and confusions are in
  `reports/meeting_eval.json`; predictions in `predictions/meeting_public_eval_{initial,finetuned}.jsonl`.
- Both scripts assert that the Client A meeting is in public_eval and that no public_eval meeting appears in train
  or dev. The assert passed on both runs.
- The weakest classes are FACT (F1 0.58) and DOCUMENT_STATUS (F1 0.48), and their main errors are each other.
  This is label overlap, not data shortage: train has 212 FACT and 324 DOCUMENT_STATUS spans. A sentence such as
  "The invoice total is INR 480,000." can be read as a fact about the case or as what a document records.
- On the Client A meeting itself, 30 of 45 spans match the gold label.

### Minutes (Task 4b)

- `scripts/store_matter_meeting.py` copies Client A's transcript, span positions (no labels) and the fine-tuned
  predictions into `artifacts/matters/matter-a/`. They are read only through `vaidh/core/access.py`
  (`read_matter_artifact`); Client B gets "not available for this client".
- `vaidh/review/minutes.py` (run by `scripts/make_minutes.py`) builds key statements, decisions, required documents,
  pending actions, risks, dates, open questions and recommendations from the predicted roles. Every item links
  `span_id`, `turn_id` and transcript offsets.
- An owner is set only if the span names one ("Arjun, please prepare the short note") or the speaker says "I will" /
  "I'll"; a deadline only if the span or a following DEADLINE span in the same turn states a date. Otherwise both are
  "not stated" (for example S033, the readable copy of the no-dues certificate). Later spans with cancel or revise
  cues mark an earlier matching item as cancelled or superseded and show the replacement. Recommendations never
  become actions (S036, "Could we send a demand letter tomorrow?", stays a recommendation).

## Task 5 – Reliability

- Client-file search (`vaidh/search/client_files.py`): a question is answered from the selected client's active
  documents plus the shared library. For "What is the status of invoice INV-2026-017?", Client A gets "received only
  INR 80,000" / "INR 400,000 remains unpaid" (petition) and "INR 480,000 was paid on 28 March 2026" (reply v1);
  Client B gets "INR 160,000 was paid on 7 April 2026 and INR 320,000 remains unpaid" (note) and Coastal Devices'
  statement. `scope_check` asserts that B's output contains neither `A-CEDAR-741` nor any sentence of A's files
  (and the reverse with B's reference `B-LOTUS-963`).
- Meeting transcript, predictions and minutes are stored per client under `artifacts/matters/<matter>/` and read
  only through `access.py`.
- `vaidh/core/cache.py` keys cached comparisons and claim results by (kind, matter, document, version, SHA-256).
  `switch_active_version` invalidates every cached result that depends on that document; the check removes 2
  entries and the recomputed date changes from 28 to 30 March 2026.
- Failures: `read_page` returns `method = "failed"` with the failed step and exception type for a file that cannot
  be opened (`open_pdf`, `FileDataError`) or a missing Tesseract (`ocr`, `TesseractNotFoundError`). A missing reranker
  falls back to Hybrid order with a warning. `scripts/check_reliability.py` runs all of these and writes
  `reports/reliability.json`.

### Optimisation

Sentence embeddings for every passage (36,436 sentences) are computed once at index build and stored with the
passage id and the SHA-256 of the passage text (`vaidh/search/sentence_vectors.py`); `answer.py` reads them instead of
encoding sentences on every query, and re-encodes only a sentence whose passage text changed.
`scripts/measure_perf.py` runs hybrid search + answer for the 10 public questions in 5 fresh processes per variant
(`reports/perf.json`):

| Variant | Cold median / mean (ms) | Warm median / mean (ms) | Peak RSS (MiB) |
| --- | --- | --- | --- |
| Before (encode sentences per query) | 312.6 / 341.4 | 285.5 / 320.2 | 941 |
| After (precomputed vectors) | 48.1 / 53.8 | 42.6 / 44.3 | 729 |

All 10 answers have identical sentences before and after. I kept the change: about 6× faster per question and lower
peak memory, at the cost of 157 s more index build time and a 56 MB file. Hybrid search alone takes a median 30.8 ms
over the full corpus.

### Growth

Of the measured steps, the dense index build grows first: it encodes every passage (163 s for 5,909 passages) and
every answer sentence (157 s for 36,436) and is linear in corpus size. BM25 scoring is next: it scores every
candidate passage on each query, so search time grows with the corpus even though it is 31 ms today. Answer
embedding no longer grows per query. A GPU would speed up encoding (dense index, sentence vectors, queries), the
reranker and NLI; it does not help BM25, which is sparse arithmetic over an inverted index on the CPU.

## Assumptions

- Page numbers are physical PDF pages counted from 1. Offsets are zero-based Unicode code points, end-exclusive.
- A citation into a PDF uses offsets into PyMuPDF's native text for that page.
- The legal corpus (`data/clean_corpus/documents.jsonl`) is public law visible to both clients.
- Uploaded files of unknown language are processed as English.
- An uploaded file that is not a duplicate or a declared revision is a new document with the id
  `upload-<owner>-<first 12 characters of its SHA-256>`.
- CER uses whitespace normalisation only.
- A pre-1996 "Arbitration Act" without a year is the 1940 Act, a different statute from the 1996 Act.
- "All train pairs" for the final rerankers means all verified pairs, training and validation, after selection.

## Known limitations

- The reranker validation set is too easy: every setting scores MRR@5 = 1.0, so the choice rests on the loss
  tie-break. The Q01–Q10 comparison has 10 queries; one query changes Recall@5 by 0.1.
- The graph did not change any result. The statute extracts have no court or date, so court and date filters
  remove them; Section 56 is not in the supplied extract. Graph records were chosen with knowledge of the reference
  documents, which would make graph-on scores optimistic if they had changed.
- The meeting model confuses FACT and DOCUMENT_STATUS, and calls some sentences with dates DEADLINE (S009 and S010
  are statements about reply dates). On the Client A meeting 15 of 45 predicted roles are wrong, and the minutes
  inherit those errors; they are not corrected by hand.
- Minutes owners and deadlines follow fixed text rules. "I accept that action" (S029) gets no owner, because it does
  not say "I will".
- Act names are found with a regular expression; unusual names can be cut short or merged with a preceding word.
- Limiting-evidence direction labels come from a small NLI model and were wrong for two of five Q10 sentences I read.
- The claim-checking rules were written while the 9 test claims (C01–C09) were visible, so 9/9 shows the rules fit
  these claims, not how they do on new ones.
- Answers are extractive: they can quote a letter or a party's submission reproduced inside a judgment. Sentences
  inside quotation marks are labelled, but a quotation without marks is not detected.
- Client filtering is enforced by convention: app code must go through `visible_versions` and `access.py`.
  `Registry.all_versions()` still returns every client's documents. A grep test (`check_gold_isolation.py`) checks
  only that app code does not name reference or gold files.
- The Hindi OCR threshold (0.02) was tuned on a single page, and Hindi OCR misreads Latin codes such as
  `OCR-2026-004`.
- Registry state and caches are not saved; they reset with the browser session.
- `cite_sentence` treats every `.` as a sentence end, so abbreviations such as "No." can cut a sentence short.
- Statute passages are split at page boundaries, so a section that runs across two pages becomes two passages.
- The Windows support has not been run on a Windows machine.

## Unfinished work

- No reranker validation set with harder candidate pools (for example the top 20 hybrid passages of each
  validation question, labelled by reading them).
- The graph has no case-to-case citation edges and does not cover the Hindi statute.
- Client-file search reads page 1 of each client document only; the supplied client files have one page.

## Libraries and AI assistance

PyMuPDF (text and page rendering), pytesseract with Tesseract 5 (OCR), Pillow, spaCy `en_core_web_sm` (person and
organisation names), rank-bm25, sentence-transformers with `BAAI/bge-small-en-v1.5` and
`cross-encoder/nli-deberta-v3-small`, transformers and PyTorch (`distilroberta-base` meeting model,
`cross-encoder/ms-marco-MiniLM-L-6-v2` rerankers), scikit-learn (F1), NetworkX (graph), psutil (memory),
Streamlit (UI), ruff (lint and format, development only). Edit distance, chunking, the registry, claim rules and
minutes rules are plain Python.

Code was written with Claude and Claude Code. The design decisions, checking the reranker training pairs (I read each
passage in its document context) and verifying the results were done by me.

## Repository layout

```
app.py                 Streamlit entry point; wires the five tabs
vaidh/core/            client access, document registry, result cache, metrics, device choice
vaidh/ingest/          PDF text, OCR, entities, chunking
vaidh/search/          sparse, dense, hybrid, filters, petition question, answers, graph, client-file search
vaidh/rerank/          training questions and pair rules, reranker
vaidh/review/          comparison, claim checking, NLI, meeting roles, minutes
vaidh/ui/              one module per tab plus shared helpers
scripts/               build, train, evaluate, smoke test, run_all_checks, submission zip
artifacts/             passages, indexes, sentence vectors, graph, models, per-client meeting files
reports/ predictions/ logs/   result tables, model outputs, run logs
docs/                  task list and drafts
data/                  the supplied student pack (not changed)
```
