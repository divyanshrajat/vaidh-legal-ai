"""Task 2 (part 2) - a small knowledge graph over 10-15 public records, used as an extra retrieval route.

Nodes   judgment records (document_id), statute provisions ("Indian Contract Act, 1872 s.74"),
        statute passages (passage_id inside statute-contract-extract).
Edges   (every edge stores the exact supporting text and its offsets)
        judgment  -MENTIONS_SECTION-> provision   regex "section 74"/"s. 74" with the Contract Act named
                                                  within 150 characters (otherwise the edge is marked
                                                  'ambiguous_act' and NOT followed)
        provision -DEFINED_IN->       statute passage containing the heading "74. Compensation ..."
        judgment  -CITES_CASE->       judgment     when the short case name of another graph record
                                                  ("Fateh Chand", "Maula Bux") appears in the text
        judgment  -SAME_DECISION_AS-> judgment     same parties in title and same decision date
                                                  (two records of one decision; kept separate, never merged)
'CITES' only says the source is mentioned - not that the court agreed with it or that the law is unchanged.

Retrieval with the graph: seeds = graph records among the top-5 Hybrid results + provisions named in
the question.  Follow up to two links.  From each reached record take its best passage for the
question (BM25 inside that record) - only if it passes the same court/date/type filters - and fuse
the graph list into the Hybrid list with reciprocal-rank fusion (weight 0.5).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from .config import ART, RRF_K
from .corpus import load_documents, load_passages
from .search import passes_filters

GRAPH_RECORDS = [
    "statute-contract-extract",      # statutory extract (Indian Contract Act ss. 73-75 pages)
    "sc-796c056cd27c4167",           # Fateh Chand v Balkishan Das (1963)
    "sc-7e4e483983b04ca5",           # Maula Bux v Union of India (1969)
    "sc-26aa2adfaf277f30",           # Maula Bux v Union of India (1969) - second record of same decision
    "sc-2438a5933b0f5db1",           # ONGC v Saw Pipes (2003)
    "sc-a2ed0c333c005b26",           # Kailash Nath Associates v DDA (2015)
    "sc-74f1b1c23655d62b",           # State of Gujarat v Saw Pipes (2023) - similar name, different case (tax)
    "sc-efbf193a24e75f12",           # R.L. Kalathia v State of Gujarat (2011)
    "sc-ab2a746e4d3deaf9",           # National Insurance v Boghara Polyfab (2008)
    "sc-4c4284c9c3e39208",           # Inder Singh Rekhi v DDA (1988)
    "statute-limitation-extract",    # Limitation Act extract
    "statute-arbitration-extract",   # Arbitration and Conciliation Act extract
]
GRAPH_QUESTIONS = ["Q01", "Q02", "Q09"]

SECTION_RE = re.compile(r"\b(?:[Ss]ection|[Ss]ec\.|\bs\.)\s?(7[345])\b")
ACT_RE = re.compile(r"Contract Act", re.I)
SHORT_NAMES = {   # how other judgments refer to the graph records (checked by reading)
    "sc-796c056cd27c4167": [r"Fateh\s+Chand"],
    "sc-7e4e483983b04ca5": [r"Maula\s+Bux"],
    "sc-2438a5933b0f5db1": [r"Saw\s+Pipes"],
    "sc-a2ed0c333c005b26": [r"Kailash\s+Nath"],
    "sc-efbf193a24e75f12": [r"Kalathia"],
    "sc-ab2a746e4d3deaf9": [r"Boghara\s+Polyfab"],
    "sc-4c4284c9c3e39208": [r"Inder\s+Singh\s+Rekhi"],
}


def _sentence_around(text, s, e, width=260):
    a = max(0, text.rfind(".", 0, s - 1) + 1, s - width)
    b = text.find(".", e)
    b = min(len(text), (b + 1) if b != -1 else e + width, e + width)
    while a < s and text[a].isspace():
        a += 1
    return a, b


def build_graph() -> dict:
    docs = load_documents()
    passages = [p for p in load_passages() if p["document_id"] in GRAPH_RECORDS]
    nodes, edges = {}, []
    for d in GRAPH_RECORDS:
        nodes[d] = {"type": docs[d]["document_type"], "title": docs[d]["title"], "date": docs[d]["decision_date"]}
    statute = docs["statute-contract-extract"]["text"]
    # provision -> statute passage (heading "74. Compensation ...")
    for sec in ("73", "74", "75"):
        pid = f"Indian Contract Act, 1872 s.{sec}"
        nodes[pid] = {"type": "provision"}
        m = re.search(rf"(?m)^\s*{sec}\.\s+[A-Z][^\n]+", statute)
        if m:
            sp = next(p for p in passages if p["document_id"] == "statute-contract-extract"
                      and p["offset_start"] <= m.start() < p["offset_end"])
            nodes[sp["passage_id"]] = {"type": "statute_passage", "page": sp["page"]}
            edges.append({"src": pid, "rel": "DEFINED_IN", "dst": sp["passage_id"], "document_id": "statute-contract-extract",
                          "offset_start": m.start(), "offset_end": m.end(), "support": statute[m.start():m.end()].strip()})
    for d in GRAPH_RECORDS:
        if not d.startswith("sc-"):
            continue
        text = docs[d]["text"]
        seen = set()
        for m in SECTION_RE.finditer(text):
            sec = m.group(1)
            window = text[max(0, m.start() - 150): m.end() + 150]
            amb = not ACT_RE.search(window)
            key = (sec, amb)
            if key in seen:
                continue
            seen.add(key)
            a, b = _sentence_around(text, *m.span())
            edges.append({"src": d, "rel": "MENTIONS_SECTION", "dst": f"Indian Contract Act, 1872 s.{sec}",
                          "document_id": d, "offset_start": a, "offset_end": b, "support": text[a:b],
                          "ambiguous_act": amb})
        for other, pats in SHORT_NAMES.items():
            if other == d:
                continue
            for pat in pats:
                if re.search(pat, docs[d]["title"]):
                    # similar name: the phrase is THIS record's own party (e.g. State of Gujarat v Saw Pipes, 2023)
                    continue
                m = re.search(pat, text)
                if m:
                    a, b = _sentence_around(text, *m.span())
                    edges.append({"src": d, "rel": "CITES_CASE", "dst": other, "document_id": d,
                                  "offset_start": a, "offset_end": b, "support": text[a:b]})
                    break
    # same decision, different record
    t1, t2 = docs["sc-7e4e483983b04ca5"], docs["sc-26aa2adfaf277f30"]
    if t1["decision_date"] == t2["decision_date"]:
        edges.append({"src": "sc-26aa2adfaf277f30", "rel": "SAME_DECISION_AS", "dst": "sc-7e4e483983b04ca5",
                      "document_id": "sc-26aa2adfaf277f30", "offset_start": 0, "offset_end": 0,
                      "support": f"titles '{t2['title']}' / '{t1['title']}', both dated {t1['decision_date']}"})
    g = {"records": GRAPH_RECORDS, "questions": GRAPH_QUESTIONS, "nodes": nodes, "edges": edges,
         "notes": ["State of Gujarat v Saw Pipes (2023, tax penalty) is a different case from ONGC v Saw Pipes (2003); "
                   "the short name 'Saw Pipes' is linked only to the 2003 record id, and the 2023 record is listed separately.",
                   "Two records of Maula Bux v Union of India (same date) are linked SAME_DECISION_AS, not merged.",
                   "Section mentions with no 'Contract Act' nearby are flagged ambiguous_act and not followed."]}
    json.dump(g, open(ART / "graph.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return g


def load_graph():
    p = ART / "graph.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else build_graph()


def graph_retrieve(engine, question: str, hybrid_results: list[dict], filters: dict, k: int = 20, max_hops: int = 2):
    """Return (fused results, graph-only passages, examined paths)."""
    g = load_graph()
    adj = defaultdict(list)
    for e in g["edges"]:
        if e.get("ambiguous_act"):
            continue
        adj[e["src"]].append(e)
        if e["rel"] == "SAME_DECISION_AS":
            adj[e["dst"]].append({**e, "src": e["dst"], "dst": e["src"]})
    seeds = []
    for r in hybrid_results[:5]:
        if r["document_id"] in g["records"] and r["document_id"] not in seeds:
            seeds.append(r["document_id"])
    for sec in set(SECTION_RE.findall(question)):
        seeds.append(f"Indian Contract Act, 1872 s.{sec}")
    paths, frontier = [], [[s] for s in seeds]
    reached: dict[str, list] = {}
    for hop in range(max_hops):
        nxt = []
        for path in frontier:
            last = path[-1] if isinstance(path[-1], str) else path[-1]["dst"]
            visited = {path[0]} | {x["dst"] for x in path[1:]}
            for e in adj.get(last, []):
                if e["dst"] in visited:      # no loops (e.g. A same-as B same-as A)
                    continue
                newp = path + [e]
                dst = e["dst"]
                reached.setdefault(dst, newp)
                paths.append(newp)
                nxt.append(newp)
        frontier = nxt
    # turn reached nodes into passages (respecting filters)
    pidx = {p["passage_id"]: i for i, p in enumerate(engine.passages)}
    sp_scores = engine.sparse.scores(question)
    cands = []
    for node, path in reached.items():
        if node in pidx:   # statute passage node
            i = pidx[node]
        elif node.startswith("sc-") or node.startswith("statute-"):
            idxs = [i for i, p in enumerate(engine.passages) if p["document_id"] == node]
            if not idxs:
                continue
            i = max(idxs, key=lambda j: sp_scores[j])
        else:
            continue
        p = engine.passages[i]
        if not passes_filters(p, filters):
            continue
        cands.append((i, float(sp_scores[i]), path))
    cands.sort(key=lambda x: -x[1])
    graph_list = cands[:10]
    fused = {}
    for r, res in enumerate(hybrid_results, 1):
        fused[res["idx"]] = fused.get(res["idx"], 0) + 1.0 / (RRF_K + r)
    for r, (i, _, _) in enumerate(graph_list, 1):
        fused[i] = fused.get(i, 0) + 0.5 / (RRF_K + r)
    order = sorted(fused.items(), key=lambda x: -x[1])[:k]
    packed = engine._pack(order, "hybrid+graph")
    gset = {i: path for i, _, path in graph_list}
    hyb = {res["idx"] for res in hybrid_results}
    for p in packed:
        if p["idx"] in gset:
            p["graph_path"] = path_to_text(gset[p["idx"]])
            p["from_graph_only"] = p["idx"] not in hyb
    graph_passages = []
    for i, sc, path in graph_list:
        pp = engine.passages[i]
        graph_passages.append({"passage_id": pp["passage_id"], "document_id": pp["document_id"], "title": pp["title"],
                               "text": pp["text"], "offset_start": pp["offset_start"], "offset_end": pp["offset_end"],
                               "path": path_to_text(path), "path_edges": [e for e in path if isinstance(e, dict)]})
    return packed, graph_passages, [path_to_text(p) for p in paths]


def path_to_text(path):
    parts = [path[0]] if isinstance(path[0], str) else []
    for e in path[1:] if isinstance(path[0], str) else path:
        parts.append(f"-[{e['rel']}]-> {e['dst']}")
    return " ".join(parts)
