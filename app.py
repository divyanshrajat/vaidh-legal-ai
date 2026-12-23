"""Vaidh - one local app for lawyers (IIT Kanpur Exploration Lab assignment).

Start:  streamlit run app.py
Every result opens its source.  Client folder is chosen in the sidebar; public law is shared,
private files / meetings / minutes / caches belong to one client only.
"""
import io
import json
import time
from pathlib import Path

import pandas as pd
import pymupdf as fitz
import streamlit as st

from vaidh.answer import build_answer, derive_petition_question
from vaidh.config import ART, ROOT, PUBLIC
from vaidh.corpus import load_documents
from vaidh.ingest import extract_entities, load_registry, resolve_path
from vaidh.review import check_claim, compare
from vaidh.workspace import (AccessDenied, PRIVATE_MARKERS, StepFailed, cache_key, invoice_answer, leak_check,
                             meeting_for, read_cache, step, write_cache)

st.set_page_config(page_title="Vaidh", layout="wide")


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading document registry (OCR results cached)...")
def get_registry():
    return load_registry(include_v2=False)


@st.cache_resource(show_spinner="Loading Sparse + Dense indexes over all 244 records...")
def get_engine():
    from vaidh.search import SearchEngine
    return SearchEngine()


@st.cache_resource(show_spinner="Loading frozen reranker...")
def get_reranker(name):
    from vaidh.reranker import load_frozen
    return load_frozen(name)


@st.cache_resource(show_spinner="Loading fine-tuned meeting model...")
def get_meeting_model():
    from vaidh.meetings import load_finetuned
    return load_finetuned()


def load_json(name):
    p = ART / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


reg = get_registry()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Vaidh")
matter = st.sidebar.radio("Client folder (matter)", ["matter-a", "matter-b"],
                          format_func=lambda m: {"matter-a": "Client A - Aster Components",
                                                 "matter-b": "Client B - Malabar Trading"}[m])
if st.session_state.get("last_matter") != matter:
    # switching client: drop every per-client result held in the session
    for k in [k for k in st.session_state.keys() if k.startswith("res_")]:
        del st.session_state[k]
    st.session_state["last_matter"] = matter
st.sidebar.caption("Public law (statutes, judgments) is shared. Private files, meeting transcripts, minutes "
                   "and cached outputs are visible only inside their own client folder.")

if matter == "matter-a":
    vers = [v.version_id for v in reg.versions_of("matter-a-response")]
    if "v2" not in vers:
        if st.sidebar.button("Upload corrected reply (response_v2.pdf)"):
            d = reg.upload(ROOT / "data/matters/matter-a/response_v2.pdf", "matter-a", "en", [1])
            st.sidebar.success(f"{d['decision']}: {d.get('document_id')} {d.get('version_id')} - {d['reason']}")
            st.rerun()
    vers = [v.version_id for v in reg.versions_of("matter-a-response")]
    cur = st.sidebar.selectbox("Reply to use now (current copy)", vers, index=vers.index(reg.current["matter-a-response"]))
    reg.set_current("matter-a-response", cur)

simulate_fail = st.sidebar.checkbox("Simulate: preferred model unavailable", False,
                                    help="Task 5 failure test - the reranker / meeting model is treated as missing.")

tabs = st.tabs(["1 Documents", "2 Research", "3 Client review", "4 Meeting minutes", "5 Reliability", "Training evidence"])


# ----------------------------------------------------------------------------- helpers
def page_png(path, page, highlights=(), boxes=None, zoom=1.6):
    doc = fitz.open(resolve_path(path))
    pg = doc[page - 1]
    for h in highlights:
        rects = pg.search_for(h) if boxes is None else []
        if boxes is not None:   # OCR page: highlight words from tesseract boxes
            toks = h.split()
            for b in boxes:
                if b["text"] in toks:
                    rects.append(fitz.Rect(b["x0"], b["y0"], b["x1"], b["y1"]))
        for r in rects:
            a = pg.add_highlight_annot(r)
            a.set_colors(stroke=(1, 0.85, 0))
            a.update()
    return pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")


def show_citation(cit):
    r = reg.open_citation(cit, matter)
    if not r["ok"]:
        st.error(r["message"])
        return
    if r["newer_copy_note"]:
        st.warning(r["newer_copy_note"])
    st.markdown(f"**{r['document_id']} {r['version_id']}**, page {r['page']}, characters {r['start']}-{r['end']} "
                f"({'current copy' if r['is_current'] else 'not the current copy'})")
    st.code(r["exact_text"])
    v = reg.get(r["document_id"], r["version_id"])
    pt = v.pages[r["page"]]
    st.image(page_png(v.path, r["page"], [r["exact_text"].split("\n")[0]], pt["boxes"] if pt["method"] == "ocr" else None),
             caption=f"Original page ({Path(v.path).name})")


def corpus_source(res):
    d = load_documents()[res["document_id"]]
    st.markdown(f"**{d['title']}** - `{res['document_id']}` chars {res['offset_start']}-{res['offset_end']} "
                f"| court: {d.get('court') or 'not recorded'} | date: {d.get('decision_date') or 'not recorded'}")
    st.write(d["text"][res["offset_start"]:res["offset_end"]])
    if d.get("original_pdf") and res.get("page"):
        st.image(page_png(ROOT / d["original_pdf"], res["page"], []), caption=f"Statute PDF page {res['page']}")
    elif d["document_type"] == "judgment":
        st.caption("Judgment PDF not supplied - showing the supplied text and offsets.")


# ============================================================================= 1 DOCUMENTS
with tabs[0]:
    st.header("Turn files into usable text")
    visible = reg.visible(matter)
    labels = [f"{v.document_id} {v.version_id}  [{'shared' if v.owner == PUBLIC else 'private ' + v.owner}]" for v in visible]
    i = st.selectbox("Document", range(len(visible)), format_func=lambda k: labels[k])
    v = visible[i]
    page = st.selectbox("Page (PDF viewer count)", sorted(v.pages))
    pt = v.pages[page]
    c1, c2 = st.columns(2)
    with c2:
        st.markdown(f"**Method:** `{pt['method']}`  |  **file sha256:** `{v.sha256[:16]}...`  |  aliases: {len(v.aliases)}")
        st.json(pt["quality"], expanded=False)
        if pt.get("fixes"):
            st.info(f"Digit fixes inside numbers: {pt['fixes']}")
        if pt["native_quality"]:
            st.caption(f"Native text rejected: {pt['native_quality']}")
        st.text_area("Extracted text", pt["text"], height=300)
        ents = extract_entities(pt["text"])
        st.markdown("**Entities** (click to open on the page)")
        sel = None
        cols = st.columns(3)
        for k, e in enumerate(ents):
            if cols[k % 3].button(f"{e['label']}: {e['text']}", key=f"ent{v.document_id}{v.version_id}{k}"):
                sel = e
    with c1:
        hl = [sel["text"]] if sel else []
        st.image(page_png(v.path, page, hl, pt["boxes"] if pt["method"] == "ocr" else None),
                 caption=f"{Path(v.path).name} page {page}" + (f" - highlighted: {sel['text']}" if sel else ""))
        if sel:
            st.success(f"{sel['label']} '{sel['text']}' at characters {sel['start']}-{sel['end']} of the extracted text.")

    st.subheader("Upload / duplicate check")
    up = st.file_uploader("Upload a PDF into this folder (or public)", type=["pdf"])
    owner = st.radio("Owner", [PUBLIC, matter], horizontal=True)
    lang = st.radio("Language", ["en", "hi"], horizontal=True)
    pg_no = st.number_input("Page to process", 1, 500, 1)
    if up is not None and st.button("Process upload"):
        tmp = ART / "uploads"
        tmp.mkdir(exist_ok=True)
        p = tmp / up.name
        p.write_bytes(up.getvalue())
        try:
            with step("upload/extract"):
                st.json(reg.upload(p, owner, lang, [int(pg_no)]))
        except StepFailed as e:
            st.error("The file could not be processed. Nothing was added.")
            st.json(e.info)
    if st.button("Import the Hindi duplicate (statute_contract_source_hi_duplicate.pdf)"):
        st.json(reg.upload(ROOT / "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf", PUBLIC, "hi", [2]))
    with st.expander("Registry log (every upload decision)"):
        st.json(reg.log)
    t1 = load_json("task1_eval.json")
    if t1:
        st.subheader("Measured: OCR CER and entity P/R/F1")
        st.table(pd.DataFrame([{k: r[k] for k in ("document_id", "method", "reference_chars", "cer_exact",
                                                   "cer_whitespace_normalised")} for r in t1["ocr"]]))
        n = t1["ner"]
        st.write(f"Entities: {n['sample_size_entities']} checked entities in {n['documents']} documents, match = "
                 f"{n['match_rule']}: P {n['precision']}, R {n['recall']}, F1 {n['f1']}")
        st.json(n["errors"])


# ============================================================================= 2 RESEARCH
with tabs[1]:
    st.header("Search the legal library")
    try:
        eng = get_engine()
        cov = eng.coverage()
        st.caption(f"Sparse index: {cov['sparse']['records']} records / {cov['sparse']['words']:,} words / "
                   f"{cov['sparse']['passages']:,} passages.  Dense index: "
                   + (f"{cov['dense']['records']} records / {cov['dense']['words']:,} words ({cov['dense']['model']})."
                      if "records" in cov["dense"] else f"UNAVAILABLE - {cov['dense']['error']}")
                   + "  Hybrid reuses both.")
    except Exception as e:
        st.error(f"Search engine failed to load: {e}")
        st.stop()

    colq, colf = st.columns([3, 2])
    with colq:
        if matter == "matter-a" and st.button("Use Client A's petition (no typing)"):
            pet = reg.get("matter-a-petition")
            st.session_state["res_question"] = derive_petition_question(pet.page_text(1))["question"]
        elif matter != "matter-a":
            st.caption("Client B has no petition in its folder.")
        q = st.text_area("Question", st.session_state.get("res_question", "Does giving a no-dues certificate always prevent a contractor from raising a genuine further claim?"))
    with colf:
        method = st.selectbox("Method", ["hybrid", "sparse", "dense"])
        use_rr = st.checkbox("Hybrid + trained reranker", True)
        use_graph = st.checkbox("Use graph links", False)
        court = st.selectbox("Court filter", [None, "Supreme Court of India"])
        dto = st.text_input("Decided on/before (YYYY-MM-DD, blank = no filter)", "")
        dtype = st.selectbox("Document type", [None, "judgment", "statutory_extract"])
    filters = {"court": court, "decision_date_to": dto or None, "document_type": dtype}
    if st.button("Search", type="primary"):
        trace = []
        try:
            with step(f"search:{method}", trace):
                res = eng.search(q, method, filters, k=20)
            graph_info = None
            if use_graph and method == "hybrid":
                from vaidh.graph import graph_retrieve
                with step("graph", trace):
                    res, gp, paths = graph_retrieve(eng, q, res, filters)
                    graph_info = (gp, paths)
            if use_rr and method == "hybrid":
                try:
                    with step("rerank", trace):
                        if simulate_fail:
                            raise FileNotFoundError("simulated: reranker checkpoint missing")
                        from vaidh.reranker import preferred_name
                        res = get_reranker(preferred_name()).rerank(q, res)
                except StepFailed as e:
                    st.warning("Reranker unavailable - showing Hybrid order instead (limited result).")
                    st.json(e.info)
            embedder = None
            try:
                from vaidh.search import get_embedder
                embedder = get_embedder()
            except Exception:
                pass
            with step("answer", trace):
                ans = build_answer(q, res, embedder)
            st.session_state["res_search"] = (res, ans, graph_info, trace)
        except StepFailed as e:
            st.error("Search failed; no answer was produced.")
            st.json(e.info)
    if "res_search" in st.session_state:
        res, ans, graph_info, trace = st.session_state["res_search"]
        st.subheader("Short answer (copied from sources)")
        st.write(ans["answer"])
        for s in ans["sentences"]:
            with st.expander(f"[{s['cite']}] {s['stance']} - {s['document_id']} chars {s['offset_start']}-{s['offset_end']}"):
                corpus_source({**s, "page": None})
        st.caption(ans.get("note", ""))
        if graph_info:
            st.subheader("Graph evidence")
            gp, paths = graph_info
            if not gp:
                st.info("Graph links found no extra passage that passes the filters - graph adds nothing here.")
            for p in gp[:5]:
                with st.expander(f"{p['passage_id']}  via  {p['path']}"):
                    for e in p["path_edges"]:
                        st.markdown(f"`{e['rel']}` support ({e['document_id']} {e['offset_start']}-{e['offset_end']}):")
                        st.code(e["support"][:600])
                    st.write(p["text"])
        st.subheader("Ranked passages")
        for r in res:
            extra = f" | rerank {r['rerank_score']} (hybrid rank {r['hybrid_rank']})" if "rerank_score" in r else ""
            g = " | GRAPH" if r.get("graph_path") else ""
            with st.expander(f"#{r['rank']}  {r['title'][:70]} ({r['decision_date'] or 'no date'})  score {r['score']}{extra}{g}"):
                if r.get("graph_path"):
                    st.caption(f"path: {r['graph_path']}")
                corpus_source(r)
        with st.expander("Step trace"):
            st.json(trace)

    ev = load_json("search_eval.json")
    if ev:
        st.subheader("Evaluation on the ten public cases (passage Recall@5 / MRR@5)")
        st.caption(ev["match_rule"])
        st.write(f"Q10 petition question (same for all methods): *{ev['petition_question']['question']}*")
        rows = []
        for m, v_ in ev["methods"].items():
            rows.append({"method": m, "Recall@5": v_["recall@5_mean"], "MRR@5": v_["mrr@5_mean"]})
        for m, v_ in ev["reranking"]["configs"].items():
            rows.append({"method": f"hybrid + {m}" + (" (preferred)" if m == ev["reranking"]["preferred"] else ""),
                         "Recall@5": v_["recall@5_mean"], "MRR@5": v_["mrr@5_mean"]})
        st.table(pd.DataFrame(rows))
        per = []
        for qi in range(10):
            row = {"query": ev["methods"]["sparse"]["per_question"][qi]["query_id"]}
            for m, v_ in ev["methods"].items():
                pq = v_["per_question"][qi]
                row[f"{m} MRR"] = round(pq["mrr@5"], 3)
                row[f"{m} first doc"] = pq["first_document_id"]
            for m, v_ in ev["reranking"]["configs"].items():
                row[f"{m} MRR"] = round(v_["per_question"][qi]["mrr@5"], 3)
            per.append(row)
        st.dataframe(pd.DataFrame(per))
        g = ev["graph"]
        st.write(f"Graph ({len(g['records'])} records, {g['edge_count']} edges) on {g['questions']}: "
                 f"MRR@5 off {g['off_mrr@5_mean']} -> on {g['on_mrr@5_mean']}; Recall@5 off {g['off_recall@5_mean']} -> on {g['on_recall@5_mean']}")
        with st.expander("Filter demonstration"):
            st.json(ev["filter_demo"])


# ============================================================================= 3 CLIENT REVIEW
with tabs[2]:
    st.header("Compare the written accounts")
    if matter != "matter-a":
        st.info("Client B has a note and a response; comparison is shown for its own documents only.")
        left, right = reg.get("matter-b-note"), reg.get("matter-b-response")
    else:
        left, right = reg.get("matter-a-petition"), reg.get("matter-a-response")
    try:
        with step("compare"):
            cmp_ = compare(reg, left, right)
    except StepFailed as e:
        st.error("Comparison failed")
        st.json(e.info)
        cmp_ = None
    if cmp_:
        st.caption(cmp_["note"])
        a_sp, b_sp = cmp_["left"]["speaker"], cmp_["right"]["speaker"]
        hdr = st.columns([1.2, 2, 2, 1])
        hdr[0].markdown("**Field**")
        hdr[1].markdown(f"**{left.document_id} {left.version_id}** - stated by {a_sp['party']} ({a_sp['role']})")
        hdr[2].markdown(f"**{right.document_id} {right.version_id}** - stated by {b_sp['party']} ({b_sp['role']})")
        hdr[3].markdown("**Flag**")
        for row in cmp_["rows"]:
            c = st.columns([1.2, 2, 2, 1])
            c[0].write(row["field"])
            for col, side in ((c[1], "left"), (c[2], "right")):
                val = row[side].get("value")
                shown = val if val is not None else "missing"
                if col.button(f"{shown}", key=f"{row['field']}{side}{left.version_id}{right.version_id}"):
                    st.session_state["res_open"] = row[side].get("evidence")
            c[3].write(("⚠️ " if row["flag"] != "agree" else "") + row["flag"])
        if st.session_state.get("res_open"):
            show_citation(st.session_state["res_open"])
        elif st.session_state.get("res_open", 0) is None:
            st.info("No sentence states this value - it is missing.")

    st.header("Check what a citation supports")
    claims = [json.loads(l) for l in open(ROOT / "data/references/claim_checks.jsonl", encoding="utf-8")]
    if matter != "matter-a":
        st.info("The nine supplied claim tests (C01-C09) belong to Client A. From Client B's folder their "
                "matter-a evidence is refused:")
        r = check_claim(reg, claims[0]["claim"], claims[0]["cited_evidence"], matter)
        st.write(f"C01 from matter-b: **{r['decision']}** - {r['reason']}")
        claims = []
    rows = []
    for c in claims:
        r = check_claim(reg, c["claim"], c["cited_evidence"], c["matter_id"])
        exp = "supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported"
        rows.append({"id": c["claim_id"], "claim": c["claim"], "cited": f"{c['cited_evidence']['document_id']} "
                     f"{c['cited_evidence'].get('version_id', '')}", "decision": r["decision"], "reason": r["reason"],
                     "expected": exp, "correct": r["decision"] == exp})
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["id", "claim", "cited", "decision", "reason", "expected", "correct"])
    if rows:
        st.dataframe(df, width="stretch")
    if rows:
      acc = df["correct"].mean()
      unsup = df[df.expected == "unsupported"]
      far = (unsup.decision == "supported").mean()
      st.write(f"Accuracy {acc:.1%} ({df.correct.sum()}/{len(df)}), false acceptance rate {far:.1%}, "
             f"supported claims accepted {((df.expected=='supported') & (df.decision=='supported')).sum()}/"
             f"{(df.expected=='supported').sum()}; decisions: {df.decision.value_counts().to_dict()}")
    st.caption("Expected decisions are used only for this score, never as checker input. Claims C01-C09 belong to "
               "matter-a; from Client B's folder, matter-a evidence is refused.")
    st.subheader("Counterfactual: same statement, different evidence (C03 vs C04)")
    stmt = "The reply says that INR 480,000 was paid on 28 March 2026."
    for vid in [v.version_id for v in reg.versions_of("matter-a-response")] if matter == "matter-a" else []:
        ev_ = {"document_id": "matter-a-response", "version_id": vid, "page": 1, "offset_start": 307, "offset_end": 360}
        r = check_claim(reg, stmt, ev_, matter)
        st.write(f"Evidence {vid}: **{r['decision']}** - {r['reason']}")
        st.code(r["evidence_text"])


# ============================================================================= 4 MEETING
with tabs[3]:
    st.header("Meeting roles and minutes")
    mfile = meeting_for(matter)
    if mfile is None:
        st.info("This client folder has no meeting transcript. Client A's meeting, minutes and cached model "
                "outputs are private to Client A and are not available here.")
        try:
            read_cache(matter, "matter-a", "minutes-any")
        except AccessDenied as e:
            st.caption(f"Access check: {e}")
    else:
        from vaidh.meetings import LABELS, build_minutes, load_split, span_inputs
        meeting = next(m for m in load_split("public_eval") if m["source_file"] == mfile)
        key = cache_key(matter, "minutes", [meeting["source_sha256"]])
        cached = read_cache(matter, matter, key)
        if cached is None:
            try:
                with step("meeting-model"):
                    if simulate_fail:
                        raise FileNotFoundError("simulated: meeting model checkpoint missing")
                    mm = get_meeting_model()
                    probs = mm.predict_proba(span_inputs(meeting))
                    preds = [LABELS[i] for i in probs.argmax(-1)]
                    conf = [float(p.max()) for p in probs]
                    minutes = build_minutes(meeting, preds)
                    cached = {"preds": preds, "conf": conf, "minutes": minutes}
                    write_cache(matter, key, cached)
            except StepFailed as e:
                st.error("Meeting model unavailable: no roles or minutes were generated (nothing invented).")
                st.json(e.info)
        if cached:
            m = cached["minutes"]
            colL, colR = st.columns([1, 1])
            with colL:
                st.subheader("Client A documents")
                pet, rep = reg.get("matter-a-petition"), reg.get("matter-a-response")
                st.caption(f"Current reply: {rep.version_id}")
                st.text(pet.page_text(1)[:900])
                st.text(rep.page_text(1)[:900])
            with colR:
                st.subheader(f"Minutes - meeting {m['meeting_date']}")
                def lst(title, items, fmt):
                    st.markdown(f"**{title}**")
                    if not items:
                        st.write("- none")
                    for it in items:
                        st.markdown(f"- {fmt(it)}  `({it['span_id']}, chars {it['offset_start']}-{it['offset_end']})`")
                lst("Decisions", m["decisions"], lambda x: f"[{x['status']}] {x['text']}")
                lst("Actions", m["actions"], lambda x: f"{x['text']} - owner: **{x['owner']}**, deadline: **{x['deadline']}**"
                    + (f" - _{x['later_change']}_" if x.get("later_change") else ""))
                lst("Suggestions (not commitments)", m["suggestions_not_commitments"], lambda x: f"{x['speaker']}: {x['text']}")
                lst("Documents required / status", m["documents_required_or_status"], lambda x: x["text"])
                lst("Relevant statements (attributed)", m["statements"], lambda x: f"{x['speaker']}: {x['text']}")
                lst("Risks", m["risks"], lambda x: x["text"])
                lst("Dates", m["dates"], lambda x: x["text"])
                lst("Open questions", m["open_questions"], lambda x: x["text"])
                lst("Needs review (predicted role does not fit the text; not used in minutes)",
                    m.get("needs_review", []), lambda x: f"{x['text']} - _{x['why']}_")
            st.subheader("Predicted role per span")
            st.dataframe(pd.DataFrame([{"span": s["span_id"], "speaker": s["speaker"], "text": s["text"],
                                        "predicted": p, "confidence": round(c, 3)}
                                       for s, p, c in zip(meeting["spans"], cached["preds"], cached["conf"])]),
                         width="stretch")
            sid = st.selectbox("Open a span in the transcript", [s["span_id"] for s in meeting["spans"]])
            s = next(x for x in meeting["spans"] if x["span_id"] == sid)
            tr = meeting["transcript"]
            st.markdown(tr[max(0, s["offset_start"] - 300):s["offset_start"]] + " **>>" + tr[s["offset_start"]:s["offset_end"]]
                        + "<<** " + tr[s["offset_end"]:s["offset_end"] + 300])
    rep_m = load_json("meeting/report.json")
    if rep_m:
        st.subheader("Initial vs fine-tuned (10 public_eval meetings)")
        st.write(f"macro-F1 {rep_m['initial']['macro_f1']} -> {rep_m['finetuned']['macro_f1']} ({rep_m['selection']})")
        st.dataframe(pd.DataFrame([{"role": l, "support": rep_m["finetuned"]["per_class"][l]["support"],
                                    "initial F1": rep_m["initial"]["per_class"][l]["f1"],
                                    "fine-tuned P": rep_m["finetuned"]["per_class"][l]["precision"],
                                    "fine-tuned R": rep_m["finetuned"]["per_class"][l]["recall"],
                                    "fine-tuned F1": rep_m["finetuned"]["per_class"][l]["f1"]}
                                   for l in rep_m["labels_in_order"]]))


# ============================================================================= 5 RELIABILITY
with tabs[4]:
    st.header("Make the application dependable")
    st.subheader("Invoice question in the selected folder")
    st.caption("'What amount and payment date do my documents state for INV-2026-017?'")
    ia = invoice_answer(reg, matter)
    st.write(ia["answer"])
    other = "matter-b" if matter == "matter-a" else "matter-a"
    leaks = leak_check(json.dumps(ia), PRIVATE_MARKERS[other])
    st.write(("✅ none of the other client's private markers appears in this answer" if not leaks
              else f"❌ {len(leaks)} private marker(s) of the other client leaked")
             + f" (checked {len(PRIVATE_MARKERS[other])} markers, e.g. its internal matter reference; not displayed here)")
    if matter == "matter-a":
        st.subheader("Corrected reply and old citation")
        old = {"document_id": "matter-a-response", "version_id": "v1", "page": 1, "offset_start": 307, "offset_end": 360}
        st.write(f"Current reply copy: **{reg.current['matter-a-response']}**")
        cur_v = reg.get("matter-a-response")
        from vaidh.review import extract_payment_fields
        f = extract_payment_fields(reg, cur_v)["fields"]
        st.write(f"Current reply states payment date: **{f['payment_date'].get('text')}**; petition date: "
                 f"**{extract_payment_fields(reg, reg.get('matter-a-petition'))['fields']['payment_date']['status']}**")
        st.markdown("Old citation (made from v1):")
        show_citation(old)
    st.subheader("Simulate a failure")
    if st.button("Process a deliberately unreadable file"):
        bad = ART / "uploads" / "corrupt_test.pdf"
        bad.parent.mkdir(exist_ok=True)
        bad.write_bytes(b"%PDF-1.4\n this is not a real pdf body \n%%EOF")
        trace = []
        try:
            with step("upload/extract", trace):
                reg.upload(bad, matter, "en", [1])
        except StepFailed as e:
            st.error("Could not read the file. It was not added; no text was invented.")
            st.json(e.info)
            st.json(trace)
    st.caption("The sidebar switch 'Simulate: preferred model unavailable' makes the reranker and meeting model fail; "
               "Research falls back to the Hybrid order with a warning and Meeting minutes refuse to invent output.")
    bm = load_json("benchmark.json")
    if bm:
        st.subheader("Before / after optimisation")
        st.table(pd.DataFrame(bm["table"]).astype(str))
        st.write(bm["conclusion"])
        st.caption(bm["setup"])
        st.markdown(f"**Growth:** {bm['growth']}")


# ============================================================================= TRAINING EVIDENCE
with tabs[5]:
    st.header("Training evidence")
    pairs_p = ROOT / "training_data" / "relevance_pairs.jsonl"
    if pairs_p.exists():
        pr = pd.DataFrame([json.loads(l) for l in open(pairs_p, encoding="utf-8")])
        st.subheader(f"Checked relevance pairs ({len(pr)} rows, {pr.question_id.nunique()} questions)")
        st.json(load_json("../training_data/pairs_report.json") or {}, expanded=False)
        st.dataframe(pr[["row", "question_id", "role", "question", "document_id", "passage_id", "label",
                         "negative_type", "reason"]], width="stretch")
    sel = load_json("reranker/selection.json")
    if sel:
        st.subheader("Reranker selection (validation only, before public evaluation)")
        st.json(sel)
        st.json(load_json("reranker/training_log.json"), expanded=False)
    rm = load_json("meeting/report.json")
    if rm:
        st.subheader("Meeting model")
        st.json({k: rm[k] for k in ("base_model", "context_rule", "selection", "hyperparameters", "initial_explained")})
        logp = ART / "meeting" / "train_log.jsonl"
        if logp.exists():
            st.dataframe(pd.DataFrame([json.loads(l) for l in open(logp, encoding="utf-8")]))
