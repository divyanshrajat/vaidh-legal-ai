# Vaidh: technical report
Divyansh Rajat · Applied AI Developer assignment, Exploration Lab, IIT Kanpur · CPU only, no paid API. The scripts in the README produce every number below.

## 1. Documents (Task 1)
`extract_page()` tries native text first and runs a quality check. Latin text fails if it is empty or has private-use glyphs. Devanagari fails if vowel signs appear outside a consonant or common words (है, वह, संविदा) are missing. A failed page is OCRed with Tesseract at 300 dpi. `protect_meaning()` then fixes O→0 and l→1 only inside numbers, so a lost "not" is reported, never invented. The Hindi statute page 2 uses a legacy font (वह came out as िह); the check caught it and switched to OCR.

**OCR, synthetic scans:** CER 1.57 % (English) and 2.27 % (Hindi); 0.0 % and 1.30 % after NFC plus whitespace normalisation on both sides.
**Rule-based entities:** 46 hand-checked entities in 6 documents, exact span + label: P 1.00, R 0.978, F1 0.989. The miss: Hindi OCR read `OCR-2026-004` as `000२-2026-004`.
**Registry:** identical SHA-256 means duplicate (the Hindi copy becomes an alias). Same owner and title (version marker removed) with text similarity > 0.75 means a corrected copy (`response_v2` → v2, 0.873). Citations keep `(document_id, version_id, page, offsets)`, so an old link opens the v1 "28 March" sentence with a "newer copy exists" note.
**Corpus:** sentence windows of about 180 words, each starting half-way through the last: 12,249 passages with offsets, 244 records, 1,000,000 words.

## 2. Search, answers, graph (Task 2)
Sparse = BM25 sparse matrix; Dense = all-MiniLM-L6-v2 cosine; Hybrid = reciprocal-rank fusion (k = 60) of both top-100 lists. Filters run first; a null filter is not applied, so Q09 still reaches the statute. The answer copies 3–5 source sentences, at most 2 per passage; limiting sentences are kept and labelled, and a weak match gives a "sources may not answer" warning. Q10's question is derived from the petition's research request and disputed facts, and is the same for every method.

| Ten public cases (passage match: same document, overlap ≥ 50 % of the shorter span) | Recall@5 | MRR@5 |
|---|---|---|
| Sparse / Dense / **Hybrid** | 0.70 / 0.65 / 0.60 | 0.533 / 0.375 / **0.550** |
| Hybrid + reranker A (preferred) / B (ablation) | 0.55 / 0.55 | 0.500 / 0.500 |

**Error:** on Q02, Q06 and Q10 the right document ranks first but a neighbouring passage wins. At document level every method has Recall@5 1.0 and Hybrid has MRR@5 0.883.
**Graph:** 12 records, 4 edge types, each edge storing its supporting text: MENTIONS_SECTION (only with "Contract Act" within 150 characters), DEFINED_IN, CITES_CASE and SAME_DECISION_AS. *State of Gujarat v Saw Pipes* (2023, tax) is not linked to *ONGC v Saw Pipes* (2003): a phrase naming a record's own party is skipped. The two Maula Bux records are linked, not merged.
**Graph off → on** (Hybrid, Q01, Q02, Q09): MRR@5 0.333 → 0.444, Recall@5 0.333 → 0.667. On Q01 the path Maula Bux –CITES_CASE→ Fateh Chand brought the reference passage to rank 3. On Q02 the graph reached Maula Bux but picked another passage. On Q09 the path s.74 –DEFINED_IN→ statute passage was already rank 1, so there was no change.

## 3. Trained reranker (Task 3)
**Data:** 63 checked pairs, 14 questions. Train: 11 questions, 54 rows from 8 families. Validation: 3 questions, 9 rows from 2 held-out families. 24 relevant, 28 hard negatives (same topic, different issue, or only a party's argument), 11 easy. `build_pairs.py` rejects rows that are not from train records, come from reference records, quote reference text (10-word shingles) or break the family split.
**Model:** cross-encoder ms-marco-MiniLM-L-6-v2 fine-tuned with pointwise BCE (Nogueira & Cho 2019). Grid lr {1e-5, 3e-5} × epochs {1, 2, 3}, picked by validation MRR@5 with the margin min(pos) − max(neg) as tie-break.
**Ablation (one change):** A trains with the hard negatives, B without. Both picked lr 1e-5 and 1 epoch. Validation MRR@5 was 1.0 for both (and for zero-shot); margins were A 4.41, B 3.55, zero-shot 3.95, so A was preferred. Both were frozen before public evaluation.
**Public result (negative):** A scored below Hybrid (MRR@5 0.50 vs 0.55), mostly because Q07's reference fell out of the top 5. On Q10 both rerankers lifted MRR@5 from 0 to 0.5. With 3 questions, validation saturated, and 54 rows are too few to shift an MS MARCO model.

## 4. Client evidence and meetings (Task 4)
**Comparison:** values are extracted at run time: status from cue phrases; amount from the "received/paid" sentence; date from that same sentence, never from issued/due/signed dates. Petition: partial, INR 80,000, date *missing*. Reply v1: full, INR 480,000, 28 March 2026. Reply v2: 30 March 2026. All 6 values and evidence offsets match `review_example.json`, which is used only for checking.
**Claim checker:** rules in order are permission, court vs party attribution, "agree" vs disputed text, party names, "establishes" vs "not stated", exact amounts/dates, attributed assertion. C01–C09: 9/9 correct, false acceptance 0/6, supported accepted 3/3. C03 is supported and C04 unsupported (date mismatch). C07 is refused without opening matter-b text.
**Meeting roles:** all-MiniLM-L6-v2 with a 12-label head, all weights updated. Input is `speaker: span` plus 2 spans of context on each side. The initial model is the same network with a random head. Macro-F1 on public_eval (337 spans) went **0.031 → 0.832**; dev picked epoch 4 of 5. Weakest classes: FACT 0.56, DOCUMENT_STATUS 0.56, DECISION 0.64. Main error: dated factual sentences in Client A's meeting were predicted as DEADLINE. A downstream rule moves those to "needs review".
**Minutes:** each item keeps its span. Owner and deadline are filled only when stated, otherwise "not stated". Negative or deferred decisions are labelled, and suggestions never become tasks.

## 5. Dependability (Task 5)
**Isolation:** `Registry.visible()`, `open_citation()` and `read_cache()` allow only public material and the selected matter. Cache keys contain the matter and document sha256, and switching client clears session results. B's invoice answer is INR 160,000 on 7 April 2026, and a leak check finds no A marker.
**Failures:** `step()` returns failed_step, error_type, message and trace. A corrupt PDF gives a clear error and is not added. With "model unavailable", search falls back to Hybrid with a warning and minutes are not invented.
**Optimisation:** BM25 moved from a per-passage loop to a precomputed sparse matrix: 31.1 → 0.69 ms per query (45×, 50 requests), index RAM 103 → 92 MiB, top-20 identical for all ten questions. Hybrid on the full corpus averages 22.8 ms per query.
**Growth:** dense encoding and the brute-force dot product slow down first. A GPU would help embedding and reranking, not BM25 or OCR.
