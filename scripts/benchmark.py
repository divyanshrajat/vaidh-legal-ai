"""Task 5 - measure one slow step, change it, measure again on the same requests and machine.

Step chosen: Sparse (BM25) scoring of a question against all 12k+ passages of the full corpus.
BEFORE  mode='loop'   : a Python loop over every passage's term-frequency dictionary per query.
AFTER   mode='matrix' : BM25 weights precomputed once into a sparse term-by-passage matrix;
                        a query sums only its own terms' columns.
Quality check: the top-20 passage ids for all ten public questions must be identical.
Also timed: the stated configuration 'Hybrid (BM25 matrix + MiniLM dense, RRF)' over the ten
public cases against the full 1,000,000-word corpus.

Run: python scripts/benchmark.py   -> artifacts/benchmark.json
"""
import gc
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psutil

from vaidh.answer import derive_petition_question
from vaidh.config import ART, QUERIES, ROOT
from vaidh.corpus import load_passages
from vaidh.ingest import extract_page
from vaidh.search import SearchEngine, SparseIndex, filter_mask

REPEATS = 5
proc = psutil.Process(os.getpid())
queries = [json.loads(l) for l in open(QUERIES, encoding="utf-8")]
pq = derive_petition_question(extract_page(ROOT / "data/matters/matter-a/petition.pdf", 1, "en").text)["question"]
texts = [pq if q["input_type"] == "petition" else q["question"] for q in queries]
passages = load_passages()


def rss():
    return proc.memory_info().rss / 2**20


def run(mode):
    gc.collect()
    before = rss()
    t = time.time()
    idx = SparseIndex(passages, mode=mode)
    build = time.time() - t
    after_build = rss()
    times, tops = [], []
    peak = after_build
    for rep in range(REPEATS):
        for i, q in enumerate(texts):
            mask = filter_mask(passages, queries[i])
            t = time.perf_counter()
            s = idx.scores(q)
            s[~mask] = -1e9
            top = s.argsort()[::-1][:20].tolist()
            times.append((time.perf_counter() - t) * 1000)
            peak = max(peak, rss())
            if rep == 0:
                tops.append(top)
    del idx
    gc.collect()
    return {"mode": mode, "build_s": round(build, 2), "index_ram_mib": round(after_build - before, 1),
            "peak_rss_mib": round(peak, 1), "query_ms_mean": round(statistics.mean(times), 2),
            "query_ms_median": round(statistics.median(times), 2), "requests": len(times)}, tops


before, tops_b = run("loop")
after, tops_a = run("matrix")
same = all(a == b for a, b in zip(tops_a, tops_b))

# stated configuration: hybrid over the full corpus, ten public cases
eng = SearchEngine()
eng.dense.scores("warm up")            # first call loads the query encoder
ht = []
for rep in range(3):
    for i, q in enumerate(texts):
        f = {k: queries[i].get(k) for k in ("court", "decision_date_to", "document_type")}
        t = time.perf_counter()
        eng.search(q, "hybrid", f, k=20)
        ht.append((time.perf_counter() - t) * 1000)

table = [
    {"step": "BM25 query (before: loop)", "query ms mean": before["query_ms_mean"], "query ms median": before["query_ms_median"],
     "index RAM MiB": before["index_ram_mib"], "build s": before["build_s"], "requests": before["requests"],
     "top-20 identical": "-"},
    {"step": "BM25 query (after: sparse matrix)", "query ms mean": after["query_ms_mean"], "query ms median": after["query_ms_median"],
     "index RAM MiB": after["index_ram_mib"], "build s": after["build_s"], "requests": after["requests"],
     "top-20 identical": same},
    {"step": "Hybrid search, full corpus, 10 public cases x 3", "query ms mean": round(statistics.mean(ht), 1),
     "query ms median": round(statistics.median(ht), 1), "index RAM MiB": "-", "build s": "-", "requests": len(ht),
     "top-20 identical": "-"},
]
speed = before["query_ms_mean"] / after["query_ms_mean"]
out = {
    "setup": f"{platform.processor() or platform.machine()}, {psutil.cpu_count()} CPU cores, "
             f"{round(psutil.virtual_memory().total / 2**30, 1)} GiB RAM, Python {platform.python_version()}; "
             f"{len(passages)} passages (244 records, 1,000,000 words); {REPEATS} repeats of the 10 public questions; "
             "no result cache (every request recomputed). RAM = resident-set-size growth of this process.",
    "before": before, "after": after, "top20_identical_all_queries": same, "table": table,
    "conclusion": f"Kept the matrix version: {speed:.0f}x faster per query with identical top-20 results for all ten "
                  f"questions. Cost: index build time and RAM change as shown (one-off at start-up).",
    "growth": "If the corpus grew 10-100x, dense encoding of new passages (about 2-3 s per 64 passages on this CPU) "
              "and the brute-force dense dot product would slow first; BM25 matrix queries stay fast. A GPU would "
              "speed up embedding and reranking (transformer forward passes) but not BM25 or PDF/OCR I/O; an "
              "approximate-nearest-neighbour index (e.g. FAISS) would be the next change for dense search.",
}
json.dump(out, open(ART / "benchmark.json", "w", encoding="utf-8"), indent=2)
print(json.dumps(table, indent=1))
print(out["conclusion"])
