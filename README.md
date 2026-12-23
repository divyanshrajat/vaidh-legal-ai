# Vaidh: a local app for lawyers

This is the Applied AI Developer assignment for Exploration Lab, IIT Kanpur. Candidate: **Divyansh Rajat**.

Vaidh is one Streamlit app. In it a lawyer can:

- open documents and check the extracted text against the page (Task 1)
- search the 1,000,000-word legal library and read a cited answer (Task 2)
- rerank results with a trained model (Task 3)
- compare the two parties' payment accounts, check citations and read meeting minutes (Task 4)
- work in a client folder that keeps private evidence separate (Task 5)

Every extracted value, answer sentence, minute item and claim decision opens its source: a page, an offset range or a transcript span.

The technical report is in `REPORT.md` (at most 2 pages).

**Trained models + dense index (too large for GitHub):** [Vaidh_Divyansh_Rajat_code.zip on Google Drive](https://drive.google.com/file/d/1GS8MLDFhWo6Q70jVuSlwGfewm5HwmWYc/view?usp=sharing) (258 MB). It is this repository plus `artifacts/` with the frozen rerankers (config_A, config_B), the fine-tuned meeting model, `dense_emb.npy`, `passages.jsonl` and `registry.pkl`. Download it, or copy its `artifacts/` folder into this repository, then run `streamlit run app.py`.

---

## 1. Install

You need Python 3.10–3.13 and about 4 GB of free RAM. A GPU is **not** needed; everything runs on CPU.

You also need **Tesseract OCR** with the English and Hindi language packs:

- Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-hin`
- Windows: install the UB-Mannheim build and tick *Hindi*, then add it to PATH
- Mac: `brew install tesseract tesseract-lang`

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Put the supplied data in place

Copy the `data/` folder from `Applied_AI_Student_Pack` into this folder. The result should look like this:

```
vaidh/
  app.py  vaidh/  scripts/  training_data/  artifacts/
  data/clean_corpus/  data/raw_pdfs/  data/matters/  data/meetings/  data/evaluation/  data/references/ ...
```

All paths are relative to this folder. If the data lives somewhere else, set `VAIDH_ROOT`.

## 3. Pretrained models

On first use, three models download from Hugging Face. They total about 250 MB and take about 1–3 minutes:

| Use | Model |
|---|---|
| Dense search embeddings, and the meeting classifier's starting point | `sentence-transformers/all-MiniLM-L6-v2` |
| Starting point of the trained reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

No paid API is used, and no login is needed.

## 4. Prepare indexes and models, then rerun every check

Run these in order. The times were measured on 2 CPU cores.

```bash
python scripts/eval_task1.py            # OCR + entities; writes artifacts/registry.pkl, task1_eval.json   (~15 s)
python -c "from vaidh.search import SearchEngine; SearchEngine()"   # passages + BM25 + dense index (~8-10 min first time)
python training_data/build_pairs.py     # 63 checked relevance pairs + leakage checks
python scripts/train_reranker.py        # select on validation, freeze config_A / config_B   (~8 min)
python scripts/train_meeting_model.py   # initial vs fine-tuned meeting model (~25-30 min on 2 CPU cores)
python scripts/eval_search.py           # Sparse/Dense/Hybrid, Hybrid+rerankers, graph off/on, filters
python scripts/eval_task4_review.py     # payment comparison vs reference, claims C01-C09, revision check
python scripts/benchmark.py             # Task 5 before/after timing + RAM
streamlit run app.py                    # open http://localhost:8501
```

If `artifacts/` is shipped with the ZIP, you can skip straight to `streamlit run app.py`. The frozen reranker checkpoints, the meeting model, the dense index and all logs and predictions are already there.

**Reset the demo:** delete `artifacts/registry.pkl` and `artifacts/cache/`, then restart the app. This takes it back to the original reply (v1) with no cached minutes.

## 5. Where each requirement is

| Requirement | Code | Output / evidence |
|---|---|---|
| Native vs OCR text, corruption check, digit fixes, entities, registry, duplicates, versions | `vaidh/ingest.py` | `artifacts/task1_eval.json`; UI tab 1 |
| Passage splitting with offsets (sentence windows, 50 % overlap) | `vaidh/corpus.py` | `artifacts/passages.jsonl` (12,249 passages; 244 records; 1,000,000 words) |
| Sparse BM25, Dense MiniLM, Hybrid RRF, filters | `vaidh/search.py` | `artifacts/search_eval.json`; UI tab 2 |
| Petition-derived question, 3–5 sentence cited answer | `vaidh/answer.py` | UI tab 2 |
| Knowledge graph (12 records), paths, graph off/on | `vaidh/graph.py` | `artifacts/graph.json`, `search_eval.json["graph"]` |
| 63 checked relevance pairs, leakage checks | `training_data/build_pairs.py` | `training_data/relevance_pairs.jsonl`, `pairs_report.json` |
| Reranker training, ablation, selection, freezing | `vaidh/reranker.py`, `scripts/train_reranker.py` | `artifacts/reranker/{config_A,config_B,training_log.json,selection.json}` |
| Payment comparison, claim checker | `vaidh/review.py` | `artifacts/task4_review_eval.json`; UI tab 3 |
| Meeting role model and minutes | `vaidh/meetings.py`, `scripts/train_meeting_model.py` | `artifacts/meeting/*`, `artifacts/meeting_model/best`; UI tab 4 |
| Client separation, cache keys, structured failures, invoice question | `vaidh/workspace.py` | UI tab 5 |
| Optimisation before/after | `scripts/benchmark.py` | `artifacts/benchmark.json`; UI tab 5 |

## 6. Assumptions (recorded as the brief asks)

1. **Passage matching rule, fixed before any evaluation.** A result passage matches a reference if it has the same `document_id` and overlaps the reference by at least 50 % of the shorter of the two spans. Each reference counts once. A document-level score is also saved as a secondary view.
2. **Filters and missing metadata.** A court or date filter excludes records whose court or date is null (the three statutory extracts). Filters that are null are not applied, so Q09 still reaches the Contract Act extract.
3. **Q10** uses the question derived from `petition.pdf` by `derive_petition_question()`. The same string is used for every method.
4. **Reranker validation.** Two whole train families are held out (Karnal Distillery; M.P. Oil Extraction), giving 3 questions and 9 rows. "Retrain on all training pairs" is read as retraining from the base model on all 54 rows of the training families with the chosen settings. Validation rows never update weights.
5. **Initial meeting model.** It is the same pretrained encoder with a randomly initialised 12-label head (seed 13) and no training.
6. **Client A's meeting** is treated as private matter-a evidence. It is never shown or cached in matter-b.
7. Party statements are always reported as **assertions**, never as verified payments or court findings.

## 7. Known limitations and unfinished work

- The **Hindi scan OCR** misreads `OCR-2026-004` as `000२-2026-004`. CER is low, but the reference ID is lost. The UI shows the page next to the text so this can be checked.
- The **trained rerankers** did not beat Hybrid on the ten public cases. Both are reported as they are; neither was re-selected after the public scores were seen. Validation (3 questions) is too small to separate the settings: every run scored MRR@5 = 1.0, so the tie-break was the score margin.
- The **claim checker and payment extractor** are rules. They pass the supplied checks, but they were written while looking at these documents, so expect lower accuracy on new wording.
- **Minutes** are rule-based on top of the predicted roles. A wrong role produces a wrong minute line. Every line keeps its span so a reviewer can check it.
- The **graph** has 12 records. Section mentions without "Contract Act" within 150 characters are flagged ambiguous and not followed, which is conservative.

## 8. Reused libraries and AI help

The app uses PyMuPDF, Tesseract (pytesseract), scikit-learn/scipy/numpy, PyTorch, Hugging Face transformers and sentence-transformers, and Streamlit.

An AI assistant (Claude) helped write code and draft documents. The relevance labels were proposed with AI help and then checked by reading every source passage. The candidate is responsible for, and can explain, every part.
