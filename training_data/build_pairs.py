"""Materialise the checked question-passage relevance pairs for Task 3.

How the rows were made (checking method)
1. Only records whose split is 'train' in data/clean_corpus/splits.jsonl were used. Each train record is
   its own case family.  Records that quote any public reference passage (10-word shingle overlap,
   found automatically: sc-a2ed0c333c005b26 Kailash Nath) are excluded entirely.
2. For each record, passages were read; a question was written from what the court actually says.
3. Relevant (1) = passage that answers the question (the court's holding or the rule it applies).
   Hard negative (0) = passage sharing words/topic that answers a different issue, or that only
   restates a party's argument / the facts.  Easy negative (0) = unrelated passage.
4. Every label below was assigned after reading the passage text (shown in relevance_pairs.jsonl).
   AI suggested candidate passages; the final label and reason were checked against the source.
   >>> Divyansh: re-read every row before submission and edit `reason` if you disagree. <<<
5. Validation = two whole families held out before training (Karnal Distillery, M.P. Oil Extraction).

Run: python training_data/build_pairs.py   -> training_data/relevance_pairs.jsonl + pairs_report.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vaidh.corpus import load_passages, load_splits, load_documents  # noqa: E402

VALIDATION_FAMILIES = {"sc-1de9278f634d1c5c", "sc-6bad088d09bc41c0"}   # document ids (1 record = 1 family)
EXCLUDED_DOCS = {"sc-a2ed0c333c005b26"}

R, H, E = "relevant", "hard_negative", "easy_negative"
Q = [
    # ---------------------------------------------------------------- TRAIN families
    ("T01", "Can arbitrators decide a dispute that the contract containing the arbitration clause is itself illegal and void?", [
        ("sc-f779aac6b4d00d4a#p0032", R, "Court holds the illegality/voidness dispute is not one the arbitrators are competent to decide under cl. 14."),
        ("sc-f779aac6b4d00d4a#p0004", R, "Headnote: dispute about validity of the contract was not one the arbitrators could decide."),
        ("sc-f779aac6b4d00d4a#p0022", H, "Same case, same words (arbitration clause, contract) but about breach disputes being covered - a different issue."),
        ("sc-f779aac6b4d00d4a#p0014", H, "Procedural history (High Court held contract illegal, set aside award); does not answer who decides."),
        ("sc-012e230ed552c956#p0002", E, "Service-law retirement dispute; unrelated."),
    ]),
    ("T02", "How far can a High Court interfere under Article 227 with orders passed in appeals under Section 37 of the Arbitration Act?", [
        ("sc-2a0201a6338e4e2f#p0028", R, "Court: Article 227 petitions lie but High Court must be extremely circumspect; only patent lack of inherent jurisdiction."),
        ("sc-2a0201a6338e4e2f#p0027", R, "Court explains why 226/227 petitions against Section 37 orders would derail arbitration."),
        ("sc-2a0201a6338e4e2f#p0016", H, "Counsel's submission about Article 227 and error of law; an argument, not the court's answer."),
        ("sc-52db978f071281c1#p0008", H, "Mentions Article 136 / jurisdiction of executing court in an arbitration award matter; different question."),
        ("sc-e821279055922c34#p0003", E, "Motor-accident injuries; unrelated."),
    ]),
    ("T03", "Does filing a suit for specific performance within the limitation period under Article 54 relieve the buyer from showing readiness and willingness?", [
        ("sc-1b274f17b9d58518#p0038", R, "States that filing within Article 54 period does not absolve the plaintiff from showing readiness and willingness."),
        ("sc-1b274f17b9d58518#p0021", R, "Cites Vidyanadam: even if suit is within limitation, plaintiff must perform within reasonable time."),
        ("sc-1b274f17b9d58518#p0016", H, "Same case: Section 28 power of court after decree; different issue."),
        ("sc-52db978f071281c1#p0015", H, "Shares 'limitation' and 'decree' but concerns delay in executing an award decree."),
        ("sc-012e230ed552c956#p0002", E, "Service-law retirement dispute; unrelated."),
    ]),
    ("T04", "Does the trial court keep jurisdiction over a specific performance decree until the sale deed is executed, so that it can extend time or rescind?", [
        ("sc-1b274f17b9d58518#p0016", R, "Quotes rule: court does not become functus officio and retains power under Section 28 until sale deed is executed."),
        ("sc-1b274f17b9d58518#p0038", H, "Mentions Section 28 extension of time but is about readiness/limitation, not the court's retained power."),
        ("sc-1b274f17b9d58518#p0021", H, "Specific performance discretion and reasonable time; does not address post-decree jurisdiction."),
        ("sc-e821279055922c34#p0003", E, "Motor-accident injuries; unrelated."),
    ]),
    ("T05", "Is mens rea required before a statutory penalty for a tax default can be imposed?", [
        ("sc-74f1b1c23655d62b#p0091", R, "Quoted holding: penalty attracted on contravention; intention irrelevant unless statute requires mens rea."),
        ("sc-74f1b1c23655d62b#p0093", R, "Penalty under Section 45(6) is statutory and mandatory; no question of mens rea."),
        ("sc-74f1b1c23655d62b#p0050", H, "Quotes text of Section 45 on imposition of penalty; shares words but says nothing about mens rea."),
        ("sc-2b81e6d39b3451b3#p0137", H, "Penal interest on an employee advance; 'penal' wording, different subject."),
        ("sc-012e230ed552c956#p0002", E, "Service-law retirement dispute; unrelated."),
    ]),
    ("T06", "Can an executing court refuse to execute an award decree because the claim was said to be time-barred or the award a sham?", [
        ("sc-52db978f071281c1#p0016", R, "Executing court cannot go behind the decree; the 'mock award' contention cannot be sustained in execution."),
        ("sc-52db978f071281c1#p0015", R, "Delay in executing within limitation gives judgment-debtor no right to challenge execution."),
        ("sc-52db978f071281c1#p0009", H, "Respondent's submission that the award was obtained surreptitiously; argument only."),
        ("sc-1b274f17b9d58518#p0038", H, "Limitation for specific performance suit; shares 'limitation' and 'decree', different issue."),
        ("sc-e821279055922c34#p0003", E, "Motor-accident injuries; unrelated."),
    ]),
    ("T07", "Do stock exchange bye-laws provide different arbitration routes for disputes between members and for disputes between a member and a non-member?", [
        ("sc-71a194b827fe7b96#p0083", R, "States that bye-laws 248(a), 249(a), 254, 259 cover member/non-member and 282-296 cover members; rules are distinct."),
        ("sc-71a194b827fe7b96#p0050", R, "States provisions for member/non-member and member/member arbitration are different and distinct."),
        ("sc-71a194b827fe7b96#p0049", H, "Same bye-laws, Defaulters' Committee distribution of assets; not about arbitration routes."),
        ("sc-8dc1834aef48911f#p0059", H, "About an arbitration clause and non-parties in an electricity licence; different instrument and issue."),
        ("sc-012e230ed552c956#p0002", E, "Service-law retirement dispute; unrelated."),
    ]),
    ("T08", "Can an arbitration clause in a licence be used to refer a dispute with someone who is not a party to that licence?", [
        ("sc-8dc1834aef48911f#p0059", R, "Arbitration clause covers only disputes between parties; the Board, a non-party, cannot be brought in through it."),
        ("sc-8dc1834aef48911f#p0054", R, "Dispute under the licence's arbitration clause must be between parties to the licence."),
        ("sc-8dc1834aef48911f#p0060", H, "Quotes Section 76 statutory arbitration; about statutory reference, not a licence clause binding a non-party."),
        ("sc-71a194b827fe7b96#p0050", H, "Lexical trap: 'non-member' arbitration under stock exchange bye-laws; different question."),
        ("sc-e821279055922c34#p0003", E, "Motor-accident injuries; unrelated."),
    ]),
    ("T09", "Must an employee who does not use a conveyance advance refund it with interest, and does failing to do so count as misconduct?", [
        ("sc-2b81e6d39b3451b3#p0134", R, "Quotes Rule 10(1): refund within one month with interest; failure makes the employee liable to disciplinary action."),
        ("sc-2b81e6d39b3451b3#p0135", R, "Continues Rule 10: misconduct plus additional interest under sub-rule (2)."),
        ("sc-2b81e6d39b3451b3#p0048", H, "House-building advance rules; same words (advance, refund, interest) but a different advance."),
        ("sc-74f1b1c23655d62b#p0050", H, "Penalty and interest under a sales tax Act; different subject."),
        ("sc-012e230ed552c956#p0002", E, "Service-law retirement dispute; unrelated."),
    ]),
    ("T10", "Is a dispute about breach of contract, where both sides accept the contract was made, covered by an arbitration clause?", [
        ("sc-f779aac6b4d00d4a#p0022", R, "Quoted rule: where parties agree the contract exists, breach/discharge disputes arise 'under' the contract and fall in the clause."),
        ("sc-f779aac6b4d00d4a#p0023", R, "Contrast in same passage: only a dispute whether a binding contract ever existed falls outside the clause."),
        ("sc-f779aac6b4d00d4a#p0032", H, "Holding on illegality/voidness not being arbitrable; related but answers the opposite situation."),
        ("sc-8dc1834aef48911f#p0060", H, "Statutory arbitration provision; shares words, different issue."),
        ("sc-e821279055922c34#p0003", E, "Motor-accident injuries; unrelated."),
    ]),
    ("T11", "Is the penalty under Section 45(6) of the Gujarat Sales Tax Act automatic once the assessed tax exceeds the tax paid?", [
        ("sc-74f1b1c23655d62b#p0093", R, "High Court view relied on: penalty under 45(6) is statutory, mandatory and automatic."),
        ("sc-74f1b1c23655d62b#p0064", R, "Explains liability to pay penalty under 45(6) on the difference of tax under 45(5)."),
        ("sc-74f1b1c23655d62b#p0050", H, "Only reproduces section text; does not answer whether the penalty is automatic."),
        ("sc-2b81e6d39b3451b3#p0136", H, "Additional/compound interest on an employee advance; 'interest' and 'penal' trap."),
        ("sc-012e230ed552c956#p0002", E, "Service-law retirement dispute; unrelated."),
    ]),
    # ---------------------------------------------------------------- VALIDATION families (held out)
    ("V01", "Does Section 80(2) of the Excise Act allow the Commissioner to impose a penalty with cancellation of the licence to follow if it is not paid?", [
        ("sc-1de9278f634d1c5c#p0008", R, "Holding: Section 80(2) does not authorise such a conditional order."),
        ("sc-1de9278f634d1c5c#p0020", H, "Quotes the Commissioner's order itself; shows the conditional order but not whether it is lawful."),
        ("sc-1de9278f634d1c5c#p0022", H, "High Court on recovery as arrears of land revenue; different issue."),
    ]),
    ("V02", "Could the excise penalty be recovered from the distillery as arrears of land revenue?", [
        ("sc-1de9278f634d1c5c#p0022", R, "High Court upheld the contention that the penalty could not be recovered as arrears of land revenue."),
        ("sc-1de9278f634d1c5c#p0002", H, "Explains Section 80(2) penalty in lieu of cancellation; does not answer recovery."),
        ("sc-1de9278f634d1c5c#p0020", H, "The Commissioner's order imposing the penalty; no answer on recovery."),
    ]),
    ("V03", "Was the State's renewal of the sal seed supply agreements under the renewal clause, without inviting tenders, illegal or arbitrary?", [
        ("sc-6bad088d09bc41c0#p0107", R, "Court: renewal cannot be held illegal or arbitrary; renewal clause not unjust or improper."),
        ("sc-6bad088d09bc41c0#p0067", H, "Counsel's submission on renewal and tenders; an argument, not the decision."),
        ("sc-6bad088d09bc41c0#p0055", H, "Counsel on earlier proceedings upholding the agreements; does not decide this renewal."),
    ]),
]


def main():
    ps = {p["passage_id"]: p for p in load_passages()}
    splits = load_splits()
    docs = load_documents()
    refs = [p for l in open(ROOT / "data/evaluation/retrieval_reference_passages.jsonl", encoding="utf-8")
            for p in json.loads(l)["relevant_passages"]]
    ref_docs = {r["document_id"] for r in refs}

    def shingles(t, n=10):
        w = re.findall(r"\w+", t.lower())
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    ref_sh = set().union(*[shingles(r["exact_text"]) for r in refs])

    rows, problems = [], []
    for qid, question, items in Q:
        role = "validation" if qid.startswith("V") else "train"
        labels = set()
        for pid, kind, reason in items:
            p = ps[pid]
            did = p["document_id"]
            # ------------- leakage / split checks (the code check that excludes public evaluation cases)
            if splits[did]["split"] != "train":
                problems.append(f"{qid} {pid}: record split is {splits[did]['split']}")
            if did in ref_docs or did in EXCLUDED_DOCS:
                problems.append(f"{qid} {pid}: public reference / excluded record")
            if shingles(p["text"]) & ref_sh:
                problems.append(f"{qid} {pid}: passage quotes public reference text")
            if (role == "train") == (did in VALIDATION_FAMILIES):
                problems.append(f"{qid} {pid}: family/role mismatch ({role})")
            lab = 1 if kind == R else 0
            labels.add(lab)
            rows.append({"row": len(rows) + 1, "question_id": qid, "question": question, "role": role,
                         "passage_id": pid, "document_id": did, "case_family_id": splits[did]["case_family_id"],
                         "offset_start": p["offset_start"], "offset_end": p["offset_end"],
                         "passage": p["text"], "label": lab, "negative_type": None if lab else kind,
                         "reason": reason, "checked": True})
        if labels != {0, 1}:
            problems.append(f"{qid}: needs both relevant and irrelevant passages")
    # duplicates
    dup = Counter((r["question_id"], r["passage_id"]) for r in rows)
    problems += [f"duplicate row {k}" for k, v in dup.items() if v > 1]

    out = ROOT / "training_data" / "relevance_pairs.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tr = [r for r in rows if r["role"] == "train"]
    va = [r for r in rows if r["role"] == "validation"]
    rep = {
        "rows_total": len(rows), "questions_total": len(Q),
        "train_rows": len(tr), "train_questions": len({r['question_id'] for r in tr}),
        "train_families": sorted({r["case_family_id"] for r in tr}),
        "validation_rows": len(va), "validation_questions": len({r['question_id'] for r in va}),
        "validation_families": sorted({r["case_family_id"] for r in va}),
        "label_counts": dict(Counter(r["label"] for r in rows)),
        "negative_types": dict(Counter(r["negative_type"] for r in rows if r["negative_type"])),
        "family_titles": {r["case_family_id"]: docs[r["document_id"]]["title"] for r in rows},
        "problems": problems,
    }
    json.dump(rep, open(ROOT / "training_data" / "pairs_report.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "family_titles"}, indent=1))
    if problems:
        raise SystemExit("FIX PROBLEMS ABOVE")


if __name__ == "__main__":
    main()
