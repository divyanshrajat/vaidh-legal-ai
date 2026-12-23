"""Task 1 - turn PDF pages into checked text, pick out entities, and keep track of document identity.

Main ideas
- extract_page(): try native (selectable) text first; run a quality check; switch to OCR when the
  native text is empty or corrupted (the Hindi statute uses a legacy font mapping, so its native
  text is unreadable even though it "looks" like Devanagari).
- protect_meaning(): after OCR, fix digit confusions (O->0, l->1 ...) only *inside* numbers and
  report whether amounts, dates and negations ("not") survived.
- Registry: identical bytes = duplicate alias; same matter + same document title (version marker
  removed) + different bytes = corrected copy (new version); otherwise = different document.
  Old citations keep (document_id, version_id) so they always reopen the copy they were made from.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf as fitz

from .config import DATA, ROOT, PUBLIC

# ----------------------------------------------------------------------------- hashing

def rel_path(path: str | Path) -> str:
    """Store paths relative to the project root, with forward slashes, so a saved registry works on any
    computer (Windows / Linux / Mac). Symlinks are not resolved on purpose."""
    import os
    p = Path(path)
    ap = p if p.is_absolute() else (ROOT / p)
    rel = os.path.relpath(os.path.abspath(ap), os.path.abspath(ROOT))
    if not rel.startswith(".."):
        return Path(rel).as_posix()
    return str(path)


def resolve_path(path: str | Path) -> Path:
    """Turn a stored path into a real file on THIS computer. Also repairs absolute paths saved on another
    machine by keeping the part from 'data/' or 'artifacts/' onwards."""
    p = Path(str(path))
    if p.is_absolute() and p.exists():
        return p
    if not p.is_absolute() and (ROOT / p).exists():
        return ROOT / p
    s = str(path).replace("\\", "/")
    for anchor in ("data/", "artifacts/"):
        i = s.find("/" + anchor)
        if i != -1:
            cand = ROOT / s[i + 1:]
            if cand.exists():
                return cand
    return ROOT / p if not p.is_absolute() else p


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

# ----------------------------------------------------------------------------- quality checks

DEV_CONS = set(chr(c) for c in range(0x0915, 0x093A)) | set(chr(c) for c in range(0x0958, 0x0960))
DEV_MATRA = set(chr(c) for c in range(0x093E, 0x094D))   # dependent vowel signs
COMMON_HI = ["है", "वह", "जो", "संविदा", "करार", "प्रस्थापना", "और", "के", "में", "की"]


def devanagari_quality(text: str) -> dict:
    """Heuristic corruption score for Hindi text.

    Legacy-font PDFs map glyphs to the wrong code points: matras appear after spaces or after
    other matras and very common words (है, वह, संविदा) never appear.  Returns a dict with
    `bad_matra_ratio`, `common_word_hits` and a boolean `corrupted`.
    """
    chars = [c for c in text if "\u0900" <= c <= "\u097F"]
    if not chars:
        return {"devanagari_chars": 0, "bad_matra_ratio": 0.0, "common_word_hits": 0, "corrupted": False}
    bad = total = 0
    prev = " "
    for c in text:
        if c in DEV_MATRA:
            total += 1
            if not (prev in DEV_CONS or prev == "\u093C"):   # matra must follow a consonant / nukta
                bad += 1
        prev = c
    words = set(re.findall(r"[\u0900-\u097F]+", text))
    hits = sum(1 for w in COMMON_HI if w in words)
    # "ि" (i-matra) is the classic legacy-font tell: glyph order is visual, not logical
    ratio = bad / total if total else 0.0
    corrupted = hits < 3 or ratio > 0.08
    return {"devanagari_chars": len(chars), "bad_matra_ratio": round(ratio, 3),
            "common_word_hits": hits, "corrupted": corrupted}


def latin_quality(text: str) -> dict:
    t = text.strip()
    if not t:
        return {"chars": 0, "corrupted": True, "reason": "no selectable text (image-only page)"}
    printable = sum(1 for c in t if c.isprintable() or c in "\n\t")
    weird = sum(1 for c in t if unicodedata.category(c) in ("Co", "Cn", "Cs"))
    alpha_words = re.findall(r"[A-Za-z]{2,}", t)
    ok = printable / len(t) > 0.97 and weird == 0 and len(alpha_words) >= 5
    return {"chars": len(t), "corrupted": not ok,
            "reason": "" if ok else "non-printable / private-use glyphs or too few words"}


# ----------------------------------------------------------------------------- OCR

def render_page(path: str | Path, page_no: int, dpi: int = 300):
    """page_no is 1-based (PDF viewer count). Returns a PIL image."""
    from PIL import Image
    doc = fitz.open(resolve_path(path))
    pix = doc[page_no - 1].get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def ocr_page(path: str | Path, page_no: int, lang: str = "eng") -> tuple[str, list[dict]]:
    """Tesseract OCR. Returns (text, word boxes in PDF points)."""
    import pytesseract
    dpi = 300
    img = render_page(path, page_no, dpi)
    tess_lang = {"en": "eng", "hi": "hin"}.get(lang, lang)
    text = pytesseract.image_to_string(img, lang=tess_lang, config="--psm 6")
    data = pytesseract.image_to_data(img, lang=tess_lang, config="--psm 6",
                                     output_type=pytesseract.Output.DICT)
    scale = 72.0 / dpi
    boxes = [
        {"text": w, "x0": data["left"][i] * scale, "y0": data["top"][i] * scale,
         "x1": (data["left"][i] + data["width"][i]) * scale, "y1": (data["top"][i] + data["height"][i]) * scale}
        for i, w in enumerate(data["text"]) if w.strip()
    ]
    return text, boxes


DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"})


def protect_meaning(text: str) -> tuple[str, list[str]]:
    """Fix OCR digit confusions *inside* numbers only and normalise spacing.

    `INR 8O,0O0` -> `INR 80,000`, `2O26` -> `2026`.  Words are never touched, so a missing
    "not" is reported rather than invented.
    """
    fixes: list[str] = []

    def fix_num(m: re.Match) -> str:
        s = m.group(0)
        new = s.translate(DIGIT_FIX)
        if new != s:
            fixes.append(f"{s!r}->{new!r}")
        return new

    # token that contains at least one digit and only digit-like characters / separators
    text = re.sub(r"(?<![A-Za-z])(?=[0-9OolISB,\.]*\d)[0-9OolISB][0-9OolISB,\.]*[0-9OolISB](?![A-Za-z])", fix_num, text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text).strip() + "\n"
    return text, fixes


def meaning_report(text: str) -> dict:
    """What a lawyer must not lose: amounts, dates and negations."""
    return {
        "amounts": re.findall(r"(?:INR|Rs\.?|₹)\s?\d[\d,]*|\d[\d,]*\s?रुपये", text),
        "dates": re.findall(DATE_RE, text),
        "negations": len(re.findall(r"\b(?:not|NOT|no|never|नहीं|न)\b", text)),
    }


# ----------------------------------------------------------------------------- page extraction

@dataclass
class PageText:
    path: str
    page: int                 # 1-based
    language: str
    method: str               # native | ocr
    text: str
    quality: dict
    native_quality: dict | None = None
    fixes: list = field(default_factory=list)
    boxes: list = field(default_factory=list)   # OCR word boxes (for highlighting)


def extract_page(path: str | Path, page: int, language: str = "en", force: str | None = None) -> PageText:
    """Native text first; switch to OCR if the check fails. `force` = 'native' | 'ocr'."""
    path = str(path)
    doc = fitz.open(resolve_path(path))
    if page < 1 or page > len(doc):
        raise ValueError(f"page {page} outside 1..{len(doc)} for {path}")
    native = doc[page - 1].get_text()
    q = devanagari_quality(native) if language == "hi" and native.strip() else latin_quality(native)
    if force == "native" or (force is None and not q["corrupted"]):
        return PageText(path, page, language, "native", native, q)
    text, boxes = ocr_page(path, page, language)
    text, fixes = protect_meaning(text)
    q2 = devanagari_quality(text) if language == "hi" else latin_quality(text)
    q2["switched_from_native_because"] = q.get("reason") or ("corrupted Devanagari (legacy font)" if q.get("corrupted") else "forced")
    return PageText(path, page, language, "ocr", text, q2, native_quality=q, fixes=fixes, boxes=boxes)


# ----------------------------------------------------------------------------- entities (rules)

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_RE = rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\s*,?\s+\d{{4}}\b|\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b"
ENTITY_PATTERNS = [
    ("AMOUNT", r"(?:INR|Rs\.?|₹)\s?\d(?:[\d,]*\d)?(?:\.\d+)?(?:/-)?|\d(?:[\d,]*\d)?\s?रुपये"),
    ("DATE", DATE_RE),
    ("LAW_REF", r"\b(?:Section|section|Sec\.|s\.)\s?\d+[A-Z]?(?:\(\d+\))?(?:\s+of\s+the\s+[A-Z][A-Za-z ]+?Act(?:,\s*\d{4})?)?"
                r"|\b(?:Indian\s+)?(?:Contract|Arbitration and Conciliation|Limitation)\s+Act(?:,\s*\d{4})?"),
    ("REFERENCE_ID", r"\b(?:INV|PO|TXN|OCR|A|B)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b"),
    ("ORG", r"\b(?:[A-Z][a-z]+\s)+(?:Components|Assemblies|Trading|Devices|Ltd\.?|Limited|Corporation|Company)\b"),
]
HI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def extract_entities(text: str) -> list[dict]:
    """Rule-based NER. Each entity keeps its exact character span so the UI can open the source."""
    ents = []
    taken: list[tuple[int, int]] = []
    for label, pat in ENTITY_PATTERNS:
        for m in re.finditer(pat, text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            # REFERENCE_ID "A-" / "B-" only when it looks like an internal code (letters+digits)
            if label == "REFERENCE_ID" and not re.search(r"\d", m.group(0)):
                continue
            ents.append({"label": label, "text": m.group(0), "start": s, "end": e})
            taken.append((s, e))
    ents.sort(key=lambda x: x["start"])
    return ents


def parse_amount(s: str) -> int | None:
    d = re.sub(r"[^\d]", "", s.translate(HI_DIGITS).split(".")[0])
    return int(d) if d else None


def parse_date(s: str) -> str | None:
    from datetime import datetime
    s2 = re.sub(r"(st|nd|rd|th)\b", "", s).replace(",", " ")
    s2 = re.sub(r"\s+", " ", s2).strip()
    for fmt in ("%d %B %Y", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s2, fmt).date().isoformat()
        except ValueError:
            pass
    return None


# ----------------------------------------------------------------------------- registry

VERSION_MARK = re.compile(r"\s*[-–]?\s*\b(?:V\d+|VERSION\s*\d+|REVISED|CORRECTED)\b", re.I)


def title_key(first_line: str) -> str:
    return re.sub(r"\s+", " ", VERSION_MARK.sub("", first_line)).strip().upper()


@dataclass
class DocVersion:
    document_id: str
    version_id: str
    owner: str               # 'public' or matter id
    path: str                # first path seen
    aliases: list
    sha256: str
    title: str
    pages: dict              # page -> PageText as dict
    uploaded_order: int

    def page_text(self, page: int = 1) -> str:
        return self.pages[page]["text"]


class Registry:
    """Keeps every copy ever uploaded. Nothing is overwritten, so old citations still resolve."""

    def __init__(self):
        self.versions: list[DocVersion] = []
        self.current: dict[str, str] = {}     # document_id -> version_id chosen as current
        self.log: list[dict] = []
        self._n = 0

    # ---- lookups
    def by_sha(self, sha):
        return next((v for v in self.versions if v.sha256 == sha), None)

    def get(self, document_id, version_id=None) -> DocVersion:
        version_id = version_id or self.current.get(document_id)
        for v in self.versions:
            if v.document_id == document_id and v.version_id == version_id:
                return v
        raise KeyError(f"{document_id}@{version_id} not found")

    def versions_of(self, document_id):
        return sorted([v for v in self.versions if v.document_id == document_id], key=lambda v: v.uploaded_order)

    def latest_version(self, document_id):
        return self.versions_of(document_id)[-1].version_id

    def visible(self, matter: str | None):
        """Client separation: public law + the selected matter's own files only."""
        return [v for v in self.versions if v.owner == PUBLIC or (matter and v.owner == matter)]

    # ---- upload
    def upload(self, path: str | Path, owner: str, language: str = "en", pages: list[int] | None = None,
               document_id: str | None = None, make_current: bool | None = None) -> dict:
        """Returns a decision dict: duplicate / new_version / new_document."""
        path = rel_path(path)
        sha = sha256_file(resolve_path(path))
        dup = self.by_sha(sha)
        if dup is not None:
            if path not in dup.aliases:
                dup.aliases.append(path)
            d = {"decision": "duplicate", "path": path, "sha256": sha, "matches": f"{dup.document_id}@{dup.version_id}",
                 "first_path": dup.path, "reason": "identical SHA-256 of the file bytes; stored as an alias, no new document"}
            self.log.append(d)
            return d

        pages = pages or [1]
        texts = {p: asdict(extract_page(resolve_path(path), p, language)) for p in pages}
        for t in texts.values():
            t["path"] = path
        first_text = texts[pages[0]]["text"]
        first_line = next((l for l in first_text.splitlines() if l.strip()), Path(path).stem)
        key = title_key(first_line)

        # same owner + same title (version marker removed) + similar text => corrected copy
        candidate = None
        for v in self.versions:
            if v.owner == owner and title_key(v.title) == key:
                sim = SequenceMatcher(None, v.page_text(min(v.pages)), first_text).ratio()
                if sim > 0.75:
                    candidate = (v, sim)
        self._n += 1
        if candidate:
            base, sim = candidate
            n = len(self.versions_of(base.document_id)) + 1
            dv = DocVersion(base.document_id, f"v{n}", owner, path, [path], sha, first_line, texts, self._n)
            self.versions.append(dv)
            if make_current:
                self.current[base.document_id] = dv.version_id
            d = {"decision": "new_version", "path": path, "sha256": sha, "document_id": base.document_id,
                 "version_id": dv.version_id, "previous": base.version_id, "text_similarity": round(sim, 3),
                 "reason": "same owner and title, different bytes => corrected copy; older version kept for old links"}
        else:
            doc_id = document_id or f"{owner}-{re.sub(r'[^a-z0-9]+', '-', key.lower()).strip('-')}"
            dv = DocVersion(doc_id, "v1", owner, path, [path], sha, first_line, texts, self._n)
            self.versions.append(dv)
            self.current[doc_id] = "v1"
            d = {"decision": "new_document", "path": path, "sha256": sha, "document_id": doc_id, "version_id": "v1",
                 "reason": "no identical bytes and no same-title document for this owner"}
        self.log.append(d)
        return d

    def set_current(self, document_id: str, version_id: str):
        self.get(document_id, version_id)
        self.current[document_id] = version_id

    # ---- citations
    def cite(self, v: DocVersion, page: int, start: int, end: int) -> dict:
        return {"document_id": v.document_id, "version_id": v.version_id, "page": page,
                "offset_start": start, "offset_end": end, "owner": v.owner, "path": v.path,
                "exact_text": v.page_text(page)[start:end]}

    def open_citation(self, cit: dict, matter: str | None) -> dict:
        """Opens exactly the cited copy. Refuses another client's file. Flags newer copies."""
        v = self.get(cit["document_id"], cit["version_id"])
        if v.owner != PUBLIC and v.owner != matter:
            return {"ok": False, "error": "access_denied",
                    "message": f"This source belongs to another client folder; it cannot be opened from {matter}."}
        text = v.page_text(cit["page"])
        latest = self.latest_version(v.document_id)
        cur = self.current.get(v.document_id)
        note = None
        if latest != v.version_id:
            note = f"A newer copy exists ({v.document_id} {latest}). This citation still shows the original {v.version_id} wording."
        return {"ok": True, "document_id": v.document_id, "version_id": v.version_id, "page": cit["page"],
                "path": v.path, "text": text, "start": cit["offset_start"], "end": cit["offset_end"],
                "exact_text": text[cit["offset_start"]:cit["offset_end"]], "newer_copy_note": note,
                "is_current": cur == v.version_id}


# ----------------------------------------------------------------------------- default load

MATTER_FILES = {
    "matter-a": [("data/matters/matter-a/petition.pdf", "matter-a-petition"),
                 ("data/matters/matter-a/response_v1.pdf", "matter-a-response")],
    "matter-b": [("data/matters/matter-b/private_note.pdf", "matter-b-note"),
                 ("data/matters/matter-b/response.pdf", "matter-b-response")],
}
PUBLIC_SAMPLES = [  # the four required public pages (1-based viewer pages)
    ("data/raw_pdfs/statute-contract_source_en.pdf", 31, "en", "statute-contract-source-en"),
    ("data/raw_pdfs/statute_contract_source_hi.pdf", 2, "hi", "statute-contract-source-hi"),
    ("data/raw_pdfs/controlled_ocr_en_scan.pdf", 1, "en", "controlled-ocr-en"),
    ("data/raw_pdfs/controlled_ocr_hi_scan.pdf", 1, "hi", "controlled-ocr-hi"),
]


def build_default_registry(include_v2: bool = False) -> Registry:
    """Loads the required pages and the client files in the order the assignment describes."""
    reg = Registry()
    for rel, page, lang, did in PUBLIC_SAMPLES:
        reg.upload(ROOT / rel, PUBLIC, lang, [page], document_id=did)
    for matter, files in MATTER_FILES.items():
        for rel, did in files:
            reg.upload(ROOT / rel, matter, "en", [1], document_id=did)
    if include_v2:
        reg.upload(ROOT / "data/matters/matter-a/response_v2.pdf", "matter-a", "en", [1])
    return reg


def registry_cache_path():
    from .config import ART
    return ART / "registry.pkl"


def load_registry(include_v2=False, use_cache=True) -> Registry:
    """OCR is slow (several seconds per page) - cache the processed registry on disk."""
    import pickle
    p = registry_cache_path()
    if use_cache and p.exists():
        reg = pickle.load(open(p, "rb"))
    else:
        reg = build_default_registry(False)
        pickle.dump(reg, open(p, "wb"))
    if include_v2 and len(reg.versions_of("matter-a-response")) < 2:
        reg.upload(ROOT / "data/matters/matter-a/response_v2.pdf", "matter-a", "en", [1])
    return reg
