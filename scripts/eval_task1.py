"""Task 1 evaluation: OCR character error rate on the two synthetic scans + entity P/R/F1 on a
small hand-checked entity list.  Writes artifacts/task1_eval.json.

Run:  python scripts/eval_task1.py
"""
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.config import ART, DATA, ROOT
from vaidh.ingest import extract_page, extract_entities, meaning_report


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm_ws(s: str) -> str:
    """Declared normalisation: Unicode NFC + collapse every whitespace run to one space + strip."""
    return " ".join(unicodedata.normalize("NFC", s).split())


def ocr_eval():
    rows = []
    for line in open(DATA / "references" / "ocr_ground_truth.jsonl", encoding="utf-8"):
        ref = json.loads(line)
        pt = extract_page(ROOT / ref["path"], ref["page"], ref["language"])
        hyp = pt.text
        exact = levenshtein(hyp, ref["reference_text"]) / len(ref["reference_text"])
        h, r = norm_ws(hyp), norm_ws(ref["reference_text"])
        cer_ws = levenshtein(h, r) / len(r)
        # meaning check: are reference amounts / negations all present?
        m_ref, m_hyp = meaning_report(ref["reference_text"]), meaning_report(hyp)
        rows.append({
            "document_id": ref["document_id"], "page": ref["page"], "method": pt.method,
            "reference_chars": len(ref["reference_text"]), "cer_exact": round(exact, 4),
            "cer_whitespace_normalised": round(cer_ws, 4), "edit_distance_normalised": levenshtein(h, r),
            "digit_fixes_applied": pt.fixes,
            "negations_ref_vs_ocr": [m_ref["negations"], m_hyp["negations"]],
            "amounts_ref": m_ref["amounts"], "amounts_ocr": m_hyp["amounts"],
            "ocr_text": hyp,
        })
    return rows


# Hand-checked entity list: (file, label, exact text, occurrence number). Checked by reading each PDF.
GOLD = {
    "data/matters/matter-a/petition.pdf": [
        ("ORG", "Aster Components", 1), ("ORG", "Horizon Assemblies", 1), ("REFERENCE_ID", "PO-2026-17", 1),
        ("REFERENCE_ID", "INV-2026-017", 1), ("AMOUNT", "INR 480,000", 1), ("DATE", "12 February 2026", 1),
        ("DATE", "15 March 2026", 1), ("AMOUNT", "INR 80,000", 1), ("AMOUNT", "INR 400,000", 1),
        ("AMOUNT", "INR 80,000", 2), ("DATE", "29 March 2026", 1), ("REFERENCE_ID", "A-CEDAR-741", 1)],
    "data/matters/matter-a/response_v1.pdf": [
        ("ORG", "Horizon Assemblies", 1), ("ORG", "Aster Components", 1), ("REFERENCE_ID", "PO-2026-17", 1),
        ("REFERENCE_ID", "INV-2026-017", 1), ("AMOUNT", "INR 480,000", 1), ("AMOUNT", "INR 480,000", 2),
        ("DATE", "28 March 2026", 1), ("REFERENCE_ID", "TXN-CEDAR-17", 1), ("DATE", "29 March 2026", 1),
        ("REFERENCE_ID", "A-CEDAR-741", 1)],
    "data/matters/matter-b/private_note.pdf": [
        ("ORG", "Malabar Trading", 1), ("ORG", "Coastal Devices", 1), ("REFERENCE_ID", "INV-2026-017", 1),
        ("AMOUNT", "INR 480,000", 1), ("ORG", "Malabar Trading", 2), ("AMOUNT", "INR 160,000", 1),
        ("DATE", "7 April 2026", 1), ("AMOUNT", "INR 320,000", 1), ("AMOUNT", "INR 210,000", 1),
        ("REFERENCE_ID", "B-LOTUS-963", 1)],
    "data/matters/matter-b/response.pdf": [
        ("ORG", "Coastal Devices", 1), ("ORG", "Malabar Trading", 1), ("REFERENCE_ID", "INV-2026-017", 1),
        ("AMOUNT", "INR\n480,000", 1), ("ORG", "Coastal Devices", 2), ("AMOUNT", "INR 160,000", 1),
        ("DATE", "7 April 2026", 1), ("REFERENCE_ID", "B-LOTUS-963", 1)],
    "data/raw_pdfs/controlled_ocr_en_scan.pdf": [
        ("REFERENCE_ID", "OCR-2026-004", 1), ("AMOUNT", "INR 480,000", 1), ("AMOUNT", "INR 80,000", 1)],
    "data/raw_pdfs/controlled_ocr_hi_scan.pdf": [
        ("REFERENCE_ID", "OCR-2026-004", 1), ("AMOUNT", "4,80,000 रुपये", 1), ("AMOUNT", "80,000 रुपये", 2)],
}


def nth_span(text, sub, n):
    i = -1
    for _ in range(n):
        i = text.find(sub, i + 1)
        if i < 0:
            return None
    return (i, i + len(sub))


def ner_eval():
    tp = fp = fn = 0
    per_doc, errors = [], []
    for rel, gold in GOLD.items():
        lang = "hi" if "_hi_" in rel else "en"
        pt = extract_page(ROOT / rel, 1, lang)
        text = pt.text
        g = set()
        for label, sub, n in gold:
            sp = nth_span(text, sub, n)
            if sp is None:   # the gold string is not in the extracted text at all (OCR error) -> a miss
                errors.append({"file": rel, "type": "missed (text not in extraction)", "label": label, "text": sub})
                fn += 1
                continue
            g.add((label, sp[0], sp[1]))
        pred = {(e["label"], e["start"], e["end"]) for e in extract_entities(text)}
        t, p_, n_ = len(g & pred), len(pred - g), len(g - pred)
        tp += t; fp += p_; fn += n_
        for lab, s, e in pred - g:
            errors.append({"file": rel, "type": "extra", "label": lab, "text": text[s:e]})
        for lab, s, e in g - pred:
            errors.append({"file": rel, "type": "missed", "label": lab, "text": text[s:e]})
        per_doc.append({"file": rel, "gold": len(gold), "predicted": len(pred), "correct": t})
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    F = 2 * P * R / (P + R) if P + R else 0
    return {"sample_size_entities": sum(len(v) for v in GOLD.values()), "documents": len(GOLD),
            "match_rule": "exact character span AND label", "tp": tp, "fp": fp, "fn": fn,
            "precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4),
            "per_document": per_doc, "errors": errors}


if __name__ == "__main__":
    out = {"ocr": ocr_eval(), "ner": ner_eval(),
           "normalisation": "cer_exact compares raw strings; cer_whitespace_normalised applies NFC and collapses whitespace on BOTH sides."}
    json.dump(out, open(ART / "task1_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for r in out["ocr"]:
        print(r["document_id"], "CER exact", r["cer_exact"], "CER ws-norm", r["cer_whitespace_normalised"], r["amounts_ocr"])
    n = out["ner"]
    print("NER", n["sample_size_entities"], "P", n["precision"], "R", n["recall"], "F1", n["f1"])
    for e in n["errors"]:
        print("  ", e)
