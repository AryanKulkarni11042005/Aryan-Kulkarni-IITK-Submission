# Vaidh – technical report

## Problem

A lawyer works on two client matters against one public library of 244 Indian judgments and statute extracts.
The app must read PDFs (including scans and broken Hindi text), search the law with citations, compare the
parties' accounts, check claims against cited evidence, turn a client meeting into minutes, and never show one
client's files to the other. All numbers below come from `reports/`, measured on an 8 GB arm64 Mac.

## Approach and results per task

**Task 1 – Documents.**
- `read_page` uses PyMuPDF text and switches to Tesseract OCR when the text is too short. For Hindi it also switches when more than 2% of words start with a vowel sign, a sign of broken font mapping.
- OCR CER is 0.00% (English) and 1.30% (Hindi). A critical-string check catches the one wrong value (`OCR-2026-004`), which the low CER alone would hide.
- Passages are offsets into the unedited text: 5,909 passages of 20–300 words, covering 1,000,000 words.
- The registry detects duplicates by SHA-256 and keeps explicit versions. A citation always opens the version it came from.

**Task 2 – Search.**
- Retrieval: BM25 and bge-small-en-v1.5, fused by reciprocal rank (k = 60), with filters applied before ranking.
- Averages over Q01–Q10:

  | Level | Sparse R@5 / MRR@5 | Dense R@5 / MRR@5 | Hybrid R@5 / MRR@5 |
  | --- | --- | --- | --- |
  | Document | 0.95 / 0.76 | 1.00 / 0.81 | 1.00 / 0.85 |
  | Passage | 0.50 / 0.37 | 0.60 / 0.26 | 0.60 / 0.38 |

- Q10 is built from the client's petition. Answers are 3–5 extracted sentences with citations. Quoted material is labelled as such, and limiting evidence is listed separately with an NLI direction label against the client's position.
- A citation graph over 11 records (94 nodes, 79 edges) links judgments to Contract Act sections and on to statute text. It changed no score for Q01, Q07 or Q09:
  - Court and date filters remove the statute passages for Q01 and Q07.
  - Section 56 is not in the supplied extract.
  - Q09 already ranked s74 first.

**Task 3 – Reranker.**
- 14 questions over 7 whole train families: 10 training and 4 validation.
- The pairs exclude non-train documents, reference documents and any 8-gram overlap with reference text. No question has Jaccard ≥ 0.5 with a public query.
- I verified 64 of 72 rows by reading each passage in its document context. Two validation negatives that leaked a training family were replaced.
- `ms-marco-MiniLM-L-6-v2` was fine-tuned with BCE over a grid of lr {1e-5, 3e-5} × epochs {1, 2, 3}.
- Every cell scored validation MRR@5 = 1.0, so the validation set is too easy. The loss tie-break chose the random-negative configuration, lr 3e-5, 3 epochs.
- Both configurations were retrained with those settings. On the shared top-20 hybrid pool for Q01–Q10:

  | Order | Passage R@5 / MRR@5 |
  | --- | --- |
  | Hybrid | 0.60 / 0.38 |
  | Hard negatives | 0.70 / 0.49 |
  | Random negatives | 0.70 / 0.46 |

- The gain comes from Q02 and Q04, and Q07 got worse. With ten queries this is weak evidence.

**Task 4 – Review.**
- The comparison reads status, amount and date only from payment sentences, and each value carries a citation and a party label. Client A's documents disagree on all three; switching the reply version changes the date from 28 to 30 March 2026.
- The claim checker runs these steps in order:
  1. Permission
  2. Exact cited text
  3. Public-judgment source
  4. Amounts and dates
  5. Attribution
  6. NLI
- Result on C01–C09: 9/9 correct, false acceptance 0.
- The meeting model is distilroberta-base with 2 context spans on each side. public_eval macro-F1 went from 0.0196 (untrained head) to 0.8404. FACT and DOCUMENT_STATUS overlap: 212 and 324 training spans, F1 0.58 and 0.48.
- Minutes come from the predicted roles:
  - Owners only from a named person or "I will". Deadlines only from a stated date.
  - Recommendations never become actions.
  - Every item links its span, turn and offsets.

**Task 5 – Reliability.**
- Client-file answers use only the selected client's active documents plus the shared library. A scope check asserts that Client B's output contains neither `A-CEDAR-741` nor any sentence from A's files.
- Meeting files are stored per client and read only through `access.py`.
- Caches are keyed by (matter, document, version, SHA-256), and switching the active version invalidates dependent results.
- Corrupt PDFs and a missing Tesseract return a structured `failed` result. A missing reranker falls back to Hybrid order.
- Precomputing sentence embeddings cut answer latency from 285.5 to 42.6 ms (warm median) and peak RSS from 941 to 729 MiB. All 10 answers stayed identical.

## Limitations

- The reranker validation set cannot separate settings, and the 10-query test set is small.
- The graph gives no gain under the supplied filters and statute coverage. Its records were chosen with knowledge of the reference documents.
- Meeting roles are wrong on 15 of 45 Client A spans (for example, dates in statements predicted as DEADLINE), and the minutes inherit those errors.
- NLI direction labels were wrong on two of five Q10 sentences.
- Client separation relies on code going through `access.py`. A grep test guards only against reading gold files.
- Registry state and caches last only for a browser session.
