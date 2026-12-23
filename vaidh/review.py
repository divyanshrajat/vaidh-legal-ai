"""Task 4 (part 1) - compare the two written accounts and check what a citation supports.

Everything shown is extracted from the selected documents at run time.  The reference files in
data/references/ are used only by scripts/eval_task4_claims.py to *score* these outputs.
"""
from __future__ import annotations

import re

from .config import PUBLIC
from .corpus import load_documents
from .ingest import DATE_RE, Registry, parse_amount, parse_date

AMOUNT_RE = r"(?:INR|Rs\.?|₹)\s?\d[\d,]*"
SENT_ABBR = re.compile(r"\b(?:No|Rs|s|vs|v|i\.e|e\.g)\.$")


def sentences(text: str) -> list[tuple[int, int, str]]:
    """Sentence spans with exact offsets. Paragraph labels like 'P2.' are not sentences."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.?!])\s+(?=[A-Z])", text):
        piece = text[start:m.start()]
        if SENT_ABBR.search(piece) or re.fullmatch(r"\s*[A-Z]{1,2}\d+\.", piece):
            if re.fullmatch(r"\s*[A-Z]{1,2}\d+\.", piece):   # drop the paragraph label itself
                start = m.end()
            continue
        out.append((start, m.start(), piece))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text.rstrip()), text[start:].rstrip()))
    res = []
    for s, e, t in out:
        lead = len(t) - len(t.lstrip())
        res.append((s + lead, e, t.strip()))
    return res


def party_of(v) -> dict:
    """Who is speaking in this document, read from its first line (e.g. 'ASTER COMPONENTS - PETITION')."""
    first = v.title
    m = re.match(r"\s*([A-Z][A-Z &.]+?)\s*-\s*([A-Z ]+?)(?:\s+V\d+)?\s*$", first)
    name = m.group(1).title() if m else first
    kind = (m.group(2).strip().lower() if m else "document")
    role = {"petition": "petitioner", "response": "respondent"}.get(kind.split()[0] if kind else "", kind)
    return {"party": name, "document_kind": kind, "role": role}


PAY_VERB = re.compile(r"\b(received|was paid|were paid|paid on|been paid|payment was completed|paid in full)\b", re.I)
FULL = re.compile(r"\b(completed in full|paid in full|fully paid|fully settled)\b", re.I)
PARTIAL = re.compile(r"\b(received only|only INR|remains unpaid|partially paid|not been fully paid|partial payment)\b", re.I)
NON_PAYMENT_DATE = re.compile(r"\b(issued|due|signed|dated|invoice was)\b", re.I)
DATE_MISSING = re.compile(r"\b(does not state|not recorded|not stated|no date)\b.*\bdate\b|\bdate\b.*\b(not recorded|not stated|missing)\b", re.I)


def extract_payment_fields(reg: Registry, v, page: int = 1) -> dict:
    """Payment status, amount received/paid and date of that payment, each with exact evidence."""
    text = v.page_text(page)
    sents = sentences(text)
    who = party_of(v)
    fields = {"payment_status": None, "amount_paid": None, "payment_date": None}

    def ev(s, e):
        c = reg.cite(v, page, s, e)
        c["stated_by"] = f"{who['party']} ({who['role']})"
        return c

    for s, e, t in sents:
        if fields["payment_status"] is None:
            if PARTIAL.search(t) and not re.search(r"\bdenies\b", t):
                fields["payment_status"] = {"value": "partial payment asserted", "evidence": ev(s, e)}
            elif FULL.search(t) and not re.search(r"\b(denies|not)\b", t):
                fields["payment_status"] = {"value": "full payment asserted", "evidence": ev(s, e)}
        if fields["amount_paid"] is None and PAY_VERB.search(t) and not re.search(r"remains unpaid", t) \
                and not re.search(r"\b(date of|denies)\b", t):
            amts = list(re.finditer(AMOUNT_RE, t))
            if amts:
                a = amts[0].group(0)
                fields["amount_paid"] = {"value": parse_amount(a), "currency": "INR", "text": a, "evidence": ev(s, e)}
                d = re.search(DATE_RE, t)
                if d and not NON_PAYMENT_DATE.search(t):
                    fields["payment_date"] = {"value": parse_date(d.group(0)), "text": d.group(0), "status": "stated",
                                              "evidence": ev(s, e)}
    if fields["payment_date"] is None:
        miss = next(((s, e) for s, e, t in sents if DATE_MISSING.search(t)), None)
        fields["payment_date"] = {"value": None, "status": "missing",
                                  "note": "No payment date is stated in this document (invoice/due/certificate dates are not payment dates).",
                                  "evidence": ev(*miss) if miss else None}
    if fields["payment_status"] is None:
        fields["payment_status"] = {"value": "not stated", "evidence": None}
    if fields["amount_paid"] is None:
        fields["amount_paid"] = {"value": None, "status": "missing", "evidence": None}
    return {"document_id": v.document_id, "version_id": v.version_id, "speaker": who, "fields": fields}


def compare(reg: Registry, left, right) -> list[dict]:
    a, b = extract_payment_fields(reg, left), extract_payment_fields(reg, right)
    rows = []
    for f in ("payment_status", "amount_paid", "payment_date"):
        va, vb = a["fields"][f].get("value"), b["fields"][f].get("value")
        if va is None or vb is None:
            flag = "one missing" if (va is None) != (vb is None) else "both missing"
        else:
            flag = "agree" if va == vb else "DISAGREE"
        rows.append({"field": f, "left": a["fields"][f], "right": b["fields"][f], "flag": flag})
    return {"left": a, "right": b, "rows": rows,
            "note": "Both columns are party assertions. No court finding is recorded in either document."}


# ----------------------------------------------------------------------------- claim checker

COURT_WORDS = re.compile(r"\b(court|tribunal|judge|bench)\s+(found|held|decided|established|ruled|determined)\b", re.I)
AGREE_WORDS = re.compile(r"\b(parties|both sides)\s+agree\b", re.I)
ESTABLISH = re.compile(r"\b(establishes|proves|confirms)\b", re.I)
DISPUTE = re.compile(r"\b(disputes?|denies|contests?|challenges?)\b", re.I)
ATTRIB = {"petition": re.compile(r"\b(petitioner|petition)\s+(asserts|says|states|claims|alleges)\b", re.I),
          "response": re.compile(r"\b(reply|response|respondent)\s+(says|states|asserts|claims)\b", re.I)}


def norm_dates(t):
    return {parse_date(d) for d in re.findall(DATE_RE, t)} - {None}


def norm_amounts(t):
    return {parse_amount(a) for a in re.findall(AMOUNT_RE, t)}


def resolve_evidence(reg: Registry, ev: dict, matter: str) -> dict:
    """Open exactly the cited copy, enforcing client permissions. Never returns another client's text."""
    did = ev["document_id"]
    docs = load_documents()
    if did in docs:   # public legal library
        d = docs[did]
        return {"ok": True, "owner": PUBLIC, "kind": d["document_type"], "title": d["title"],
                "text": d["text"][ev["offset_start"]:ev["offset_end"]]}
    try:
        v = reg.get(did, ev.get("version_id"))
    except KeyError:
        return {"ok": False, "reason": f"cited source {did}@{ev.get('version_id')} not found"}
    if v.owner not in (PUBLIC, matter):
        return {"ok": False, "reason": "access denied: cited source belongs to a different client folder "
                                       "(its text was not opened or shown)", "owner": "other client"}
    t = v.page_text(ev.get("page", 1))[ev["offset_start"]:ev["offset_end"]]
    return {"ok": True, "owner": v.owner, "kind": party_of(v)["document_kind"], "title": v.title, "text": t,
            "version_id": v.version_id}


def check_claim(reg: Registry, claim: str, evidence: dict, matter: str) -> dict:
    """Return supported / unsupported / needs review with a reason.  Rule order matters."""
    r = resolve_evidence(reg, evidence, matter)
    if not r["ok"]:
        return {"decision": "unsupported", "reason": r["reason"], "evidence_text": None}
    ev = r["text"]
    kind = r["kind"]
    out = lambda d, why: {"decision": d, "reason": why, "evidence_text": ev, "evidence_kind": kind}

    # 1. who is said to have made the statement?
    if COURT_WORDS.search(claim) and kind not in ("judgment",):
        return out("unsupported", f"The claim attributes a finding to a court, but the cited text is a party's {kind}; "
                                  "a party assertion is not a court finding.")
    if AGREE_WORDS.search(claim) and DISPUTE.search(ev):
        return out("unsupported", "The claim says the parties agree, but the cited passage records that the point is disputed.")
    # 2a. parties / subject named in the claim must appear in the evidence
    names = set(re.findall(r"\b[A-Z][a-z]+ (?:Components|Assemblies|Trading|Devices)\b", claim))
    if names and not all(n in ev for n in names):
        return out("unsupported", f"The cited passage does not mention {', '.join(sorted(names))}; "
                                  f"a {kind} about other parties cannot establish this private payment.")
    # 2. values must match exactly (amounts, dates)
    ca, cd = norm_amounts(claim), norm_dates(claim)
    ea, ed = norm_amounts(ev), norm_dates(ev)
    if ESTABLISH.search(claim) and re.search(r"\b(does not state|not recorded|not stated)\b", ev):
        return out("unsupported", "The cited passage says the information is not stated, so it cannot establish the claimed value.")
    if cd and not cd <= ed:
        return out("unsupported", f"Date mismatch: claim states {sorted(cd)}, cited passage states {sorted(ed) or 'no date'}.")
    if ca and not ca <= ea:
        return out("unsupported", f"Amount mismatch: claim states {sorted(ca)}, cited passage states {sorted(ea) or 'no amount'}.")
    # 4. attributed party assertions
    for k, pat in ATTRIB.items():
        if pat.search(claim):
            if k not in (kind or ""):
                return out("unsupported", f"The claim attributes the statement to the {k}, but the cited source is a {kind}.")
            if (ca or cd) and ca <= ea and cd <= ed:
                return out("supported", f"The cited {kind} sentence states these values; supported as the party's assertion "
                                        "(not proof that the payment happened).")
            claim_words = set(re.findall(r"[a-z]{4,}", claim.lower())) - {"petitioner", "asserts", "reply", "says", "that"}
            hit = len([w for w in claim_words if w in ev.lower()]) / max(1, len(claim_words))
            if hit >= 0.6:
                return out("supported", "The cited sentence makes this statement; supported as a party assertion.")
            return out("needs review", "Attribution matches but the wording only partly overlaps.")
    # 5. unattributed factual claim backed only by a party document
    if kind in ("petition", "response", "note") and (ca or cd):
        return out("unsupported", "The claim states the payment as fact, but the source is only one party's assertion.")
    return out("needs review", "The checker could not decide from the cited passage alone.")
