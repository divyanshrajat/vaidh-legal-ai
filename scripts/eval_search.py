"""Task 2 + Task 3 public evaluation on the ten supplied cases (Q01-Q09 + petition Q10).

Writes artifacts/search_eval.json with:
- coverage of every index (records / words / passages)
- the petition-derived question used for Q10 (identical for every method)
- per-question Recall@5 and MRR@5 for Sparse, Dense, Hybrid
- Hybrid top-20 pool reranked by the two FROZEN rerankers (config_A, config_B): Recall@5, MRR@5
- graph off vs on for the three graph questions (Hybrid, same filters)
- filter demonstrations (misleading word match; date filter excluding later decisions)

Matching rule is fixed before running (see vaidh.search.MATCH_RULE).
Run: python scripts/eval_search.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.answer import derive_petition_question
from vaidh.config import ART, QUERIES, REFERENCES, ROOT
from vaidh.graph import GRAPH_QUESTIONS, graph_retrieve, load_graph
from vaidh.ingest import extract_page
from vaidh.reranker import load_frozen, preferred_name
from vaidh.search import MATCH_RULE, SearchEngine, doc_recall_mrr_at_k, recall_mrr_at_k

queries = [json.loads(l) for l in open(QUERIES, encoding="utf-8")]
refs = {json.loads(l)["query_id"]: json.loads(l)["relevant_passages"] for l in open(REFERENCES, encoding="utf-8")}

petition_text = extract_page(ROOT / "data/matters/matter-a/petition.pdf", 1, "en").text
pq = derive_petition_question(petition_text)
for q in queries:
    q["search_text"] = pq["question"] if q["input_type"] == "petition" else q["question"]

eng = SearchEngine()
out = {"match_rule": MATCH_RULE, "coverage": eng.coverage(), "petition_question": pq, "methods": {}, "per_question": {}}


def filt(q):
    return {k: q.get(k) for k in ("court", "decision_date_to", "document_type")}


def top_docs(res, n=5):
    seen, out_ = [], []
    for r in res:
        if r["document_id"] not in seen:
            seen.append(r["document_id"])
    return seen[:n]


# ---------------------------------------------------------------- Task 2: sparse / dense / hybrid
pools = {}
for method in ("sparse", "dense", "hybrid"):
    rows = []
    for q in queries:
        t = time.time()
        res = eng.search(q["search_text"], method, filt(q), k=20)
        ms = round((time.time() - t) * 1000, 1)
        m = recall_mrr_at_k(res, refs[q["query_id"]])
        m.update(doc_recall_mrr_at_k(res, refs[q["query_id"]]))
        rows.append({"query_id": q["query_id"], **m, "ms": ms, "top5_passages": [r["passage_id"] for r in res[:5]],
                     "first_document_id": res[0]["document_id"] if res else None, "top5_documents": top_docs(res)})
        if method == "hybrid":
            pools[q["query_id"]] = res
    out["methods"][method] = {
        "recall@5_mean": round(sum(r["recall@5"] for r in rows) / len(rows), 4),
        "mrr@5_mean": round(sum(r["mrr@5"] for r in rows) / len(rows), 4),
        "doc_recall@5_mean": round(sum(r["doc_recall@5"] for r in rows) / len(rows), 4),
        "doc_mrr@5_mean": round(sum(r["doc_mrr@5"] for r in rows) / len(rows), 4), "per_question": rows}
    print(f"{method:7s} R@5 {out['methods'][method]['recall@5_mean']:.3f}  MRR@5 {out['methods'][method]['mrr@5_mean']:.3f}")

# ---------------------------------------------------------------- Task 3: rerank the same Hybrid pools
out["reranking"] = {"pool": "Hybrid top-20 per question (all if fewer), same pool for every configuration; "
                            "no reference passage is ever inserted", "preferred": preferred_name(), "configs": {}}
rer_orders = {}
for name in ("config_A", "config_B"):
    model = load_frozen(name)
    rows = []
    for q in queries:
        pool = pools[q["query_id"]]
        rr = model.rerank(q["search_text"], pool)
        rer_orders.setdefault(q["query_id"], {})[name] = rr
        m = recall_mrr_at_k(rr, refs[q["query_id"]])
        m.update(doc_recall_mrr_at_k(rr, refs[q["query_id"]]))
        rows.append({"query_id": q["query_id"], **m, "pool_size": len(pool),
                     "top5": [(r["passage_id"], r["rerank_score"], r["hybrid_rank"]) for r in rr[:5]]})
    out["reranking"]["configs"][name] = {
        "recall@5_mean": round(sum(r["recall@5"] for r in rows) / len(rows), 4),
        "mrr@5_mean": round(sum(r["mrr@5"] for r in rows) / len(rows), 4),
        "doc_recall@5_mean": round(sum(r["doc_recall@5"] for r in rows) / len(rows), 4),
        "doc_mrr@5_mean": round(sum(r["doc_mrr@5"] for r in rows) / len(rows), 4), "per_question": rows}
    print(f"Hybrid+{name} R@5 {out['reranking']['configs'][name]['recall@5_mean']:.3f}  "
          f"MRR@5 {out['reranking']['configs'][name]['mrr@5_mean']:.3f}")

# rank of the same document in hybrid vs both configs (for the handwritten answer 6)
rank_table = []
for q in queries:
    ref_doc = refs[q["query_id"]][0]["document_id"]
    row = {"query_id": q["query_id"], "reference_document": ref_doc}
    row["hybrid_first_rank_of_doc"] = next((r["rank"] for r in pools[q["query_id"]] if r["document_id"] == ref_doc), None)
    for name in ("config_A", "config_B"):
        row[f"{name}_first_rank_of_doc"] = next((r["rank"] for r in rer_orders[q["query_id"]][name]
                                                if r["document_id"] == ref_doc), None)
    rank_table.append(row)
out["reranking"]["same_document_rank"] = rank_table

# ---------------------------------------------------------------- graph off vs on
g = load_graph()
out["graph"] = {"records": g["records"], "questions": GRAPH_QUESTIONS, "edge_count": len(g["edges"]), "per_question": []}
off, on = [], []
for q in queries:
    if q["query_id"] not in GRAPH_QUESTIONS:
        continue
    base = pools[q["query_id"]]
    fused, gp, paths = graph_retrieve(eng, q["search_text"], base, filt(q))
    m_off, m_on = recall_mrr_at_k(base, refs[q["query_id"]]), recall_mrr_at_k(fused, refs[q["query_id"]])
    off.append(m_off); on.append(m_on)
    out["graph"]["per_question"].append({"query_id": q["query_id"], "off": m_off, "on": m_on,
                                         "graph_passages_after_filters": [(p["passage_id"], p["path"]) for p in gp],
                                         "examined_paths": paths[:15],
                                         "top5_on": [(r["passage_id"], r.get("graph_path")) for r in fused[:5]]})
for key, lst in (("off", off), ("on", on)):
    out["graph"][f"{key}_recall@5_mean"] = round(sum(x["recall@5"] for x in lst) / len(lst), 4)
    out["graph"][f"{key}_mrr@5_mean"] = round(sum(x["mrr@5"] for x in lst) / len(lst), 4)
print("graph off/on MRR@5", out["graph"]["off_mrr@5_mean"], out["graph"]["on_mrr@5_mean"],
      "R@5", out["graph"]["off_recall@5_mean"], out["graph"]["on_recall@5_mean"])

# ---------------------------------------------------------------- filter demonstrations
q1 = next(q for q in queries if q["query_id"] == "Q01")
nofilter = eng.search(q1["question"], "hybrid", {}, k=10)
withf = eng.search(q1["question"], "hybrid", filt(q1), k=10)
out["filter_demo"] = {
    "query": "Q01 with and without its court/date filter",
    "without_filter_top5": [(r["document_id"], r["decision_date"], r["title"]) for r in nofilter[:5]],
    "with_filter_top5": [(r["document_id"], r["decision_date"], r["title"]) for r in withf[:5]],
    "excluded_by_date": sorted({(r["document_id"], r["decision_date"]) for r in nofilter
                                if r["decision_date"] and r["decision_date"] > "2005-12-31"}),
    "excluded_missing_metadata": sorted({r["document_id"] for r in nofilter if r["court"] is None}),
    "explanation": "Statutory extracts have no court/date metadata, so a court or date filter excludes them; "
                   "Q09 has null court/date filters and therefore still reaches the Contract Act extract.",
}
json.dump(out, open(ART / "search_eval.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved artifacts/search_eval.json")
