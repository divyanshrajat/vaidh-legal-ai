"""Task 4 (part 1) evaluation.
1. Payment comparison extracted at run time is checked against data/references/review_example.json
   (reference used ONLY here, after extraction).
2. Claim checker run on C01-C09; reference_status used only for scoring.
3. Revision check: v1 -> v2 changes the stated date, old citation still opens v1.
Run: python scripts/eval_task4_review.py  -> artifacts/task4_review_eval.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.config import ART, DATA
from vaidh.ingest import load_registry
from vaidh.review import check_claim, compare, extract_payment_fields

reg = load_registry(include_v2=True)
reg.set_current("matter-a-response", "v1")
cmp_ = compare(reg, reg.get("matter-a-petition"), reg.get("matter-a-response", "v1"))
ref = json.load(open(DATA / "references" / "review_example.json", encoding="utf-8"))

STATUS = {"partial payment asserted": "partial_payment_asserted", "full payment asserted": "full_payment_asserted"}
checks = []
for f, row in zip(ref["fields"], cmp_["rows"]):
    for side, key in (("left", "petition"), ("right", "response_v1")):
        got = row[side]
        exp = f[key]
        val = STATUS.get(got.get("value"), got.get("value"))
        ok_val = val == exp.get("value")
        ev = got.get("evidence") or {}
        ok_ev = (ev.get("offset_start"), ev.get("offset_end")) == (exp["evidence"]["offset_start"], exp["evidence"]["offset_end"])
        checks.append({"field": f["field"], "document": key, "extracted": val, "expected": exp.get("value"),
                       "value_ok": ok_val, "evidence_offsets": (ev.get("offset_start"), ev.get("offset_end")),
                       "evidence_ok": ok_ev})

claims = [json.loads(l) for l in open(DATA / "references" / "claim_checks.jsonl", encoding="utf-8")]
res = []
for c in claims:
    r = check_claim(reg, c["claim"], c["cited_evidence"], c["matter_id"])   # reference_status NOT passed
    exp = "supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported"
    res.append({"claim_id": c["claim_id"], "claim": c["claim"], "decision": r["decision"], "reason": r["reason"],
                "expected": exp, "reference_status": c["reference_status"], "correct": r["decision"] == exp})
n_unsup = sum(r["expected"] == "unsupported" for r in res)
summary = {
    "accuracy": round(sum(r["correct"] for r in res) / len(res), 4),
    "false_acceptance_rate": round(sum(r["expected"] == "unsupported" and r["decision"] == "supported" for r in res) / n_unsup, 4),
    "supported_accepted": f"{sum(r['expected'] == 'supported' and r['decision'] == 'supported' for r in res)}/"
                          f"{sum(r['expected'] == 'supported' for r in res)}",
    "decision_counts": dict(Counter(r["decision"] for r in res)),
    "needs_review_count": sum(r["decision"] == "needs review" for r in res),
}
v2 = extract_payment_fields(reg, reg.get("matter-a-response", "v2"))["fields"]["payment_date"]
old = reg.open_citation({"document_id": "matter-a-response", "version_id": "v1", "page": 1,
                         "offset_start": 307, "offset_end": 360}, "matter-a")
out = {"comparison_checks": checks, "comparison_all_ok": all(c["value_ok"] and c["evidence_ok"] for c in checks),
       "claims": res, "claims_summary": summary,
       "revision": {"v2_payment_date": v2.get("value"), "old_citation_text": old["exact_text"],
                    "old_citation_note": old["newer_copy_note"]},
       "limitation": "The checker is rule-based (attribution, agreement, values, party names). It was written while "
                     "looking at these nine public cases, so 9/9 overstates how it would do on new wording; "
                     "paraphrased claims without amounts/dates fall back to word overlap or 'needs review'."}
json.dump(out, open(ART / "task4_review_eval.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for c in checks:
    print(c)
for r in res:
    print(r["claim_id"], r["decision"], r["expected"], r["correct"])
print(summary, out["revision"])
