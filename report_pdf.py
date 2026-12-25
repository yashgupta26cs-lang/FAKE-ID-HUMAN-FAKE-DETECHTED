"""
VeriBorder - on-demand PDF verification report (fpdf2, pure Python, no images embedded).

build_report(payload) takes the JSON that /api/screen returned for one scan and
returns the PDF bytes. Kept separate from app.py so fpdf2 is only imported when an
officer actually asks for a report.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fpdf import FPDF

NAVY = (7, 11, 20)
INK = (15, 23, 42)
MUTED = (71, 85, 105)
LINE = (148, 163, 184)
CYAN = (56, 189, 248)
VERDICT_COLOURS = {"real": (5, 150, 105), "fake": (220, 38, 38), "review": (217, 119, 6)}
VERDICT_LABELS = {"real": "REAL", "fake": "FAKE", "review": "CHECK AGAIN"}
SUMMARIES = {
    "real": "The document passed every check and the live face matches its photo.",
    "fake": "This document failed at least one critical check. Do not accept it.",
    "review": "Some checks were not conclusive. A person should review this document before accepting it.",
    "quality": "The photo is too blurry or badly lit for a reliable check. No authenticity decision was made.",
}

_FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts")


def _font_path(name: str) -> Optional[str]:
    for d in _FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def _kind(code: str) -> str:
    code = (code or "").upper()
    if code.startswith("CLEAR"):
        return "real"
    if code.startswith("REJECT"):
        return "fake"
    return "review"


def _date(iso: Optional[str]) -> str:
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%d %b %Y")
    except ValueError:
        return str(iso)


def _stamp(iso: Optional[str]) -> str:
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M:%S UTC")
    except ValueError:
        return str(iso)


def _pct(x: Any) -> str:
    try:
        return f"{round(float(x) * 100)}%"
    except (TypeError, ValueError):
        return "-"


class _Report(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        regular, bold, mono = (_font_path("DejaVuSans.ttf"), _font_path("DejaVuSans-Bold.ttf"),
                               _font_path("DejaVuSansMono.ttf"))
        self.unicode = bool(regular and bold and mono)
        if self.unicode:
            self.add_font("Sans", "", regular)
            self.add_font("Sans", "B", bold)
            self.add_font("Mono", "", mono)
            self.sans, self.mono = "Sans", "Mono"
        else:  # core fonts: latin-1 only
            self.sans, self.mono = "Helvetica", "Courier"
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(16, 16, 16)

    def t(self, text: Any) -> str:
        s = "" if text is None else str(text)
        if self.unicode:
            return s
        for a, b in (("—", "-"), ("–", "-"), ("·", "|"), ("×", "x"), ("≥", ">="), ("“", '"'), ("”", '"'), ("’", "'")):
            s = s.replace(a, b)
        return s.encode("latin-1", "replace").decode("latin-1")

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font(self.sans, "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(0, 5, self.t("VeriBorder — synthetic demonstration system. Decisions require officer review."),
                  align="L")
        self.cell(0, 5, f"Page {self.page_no()}/{{nb}}", align="R")


def _section(pdf: _Report, title: str) -> None:
    if pdf.get_y() + 30 > pdf.page_break_trigger:   # keep a heading with its first rows
        pdf.add_page()
    pdf.ln(4)
    pdf.set_font(pdf.sans, "B", 9)
    pdf.set_text_color(*INK)
    pdf.cell(0, 6, pdf.t(title.upper()), new_x="LMARGIN", new_y="NEXT")
    y = pdf.get_y()
    pdf.set_draw_color(*INK)
    pdf.set_line_width(0.5)
    pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
    pdf.ln(2.5)


def _rows(pdf: _Report, rows: List[Tuple[str, str]], key_w: float = 52, mono_keys: Tuple[str, ...] = ()) -> None:
    width = pdf.w - pdf.l_margin - pdf.r_margin
    pdf.set_draw_color(*LINE)
    pdf.set_line_width(0.2)
    for key, value in rows:
        # Measure first, then break the page ourselves: a row must never straddle a page.
        pdf.set_font(pdf.sans, "", 9)
        n_key = len(pdf.multi_cell(key_w, 5.6, pdf.t(key), dry_run=True, output="LINES"))
        pdf.set_font(pdf.mono if key in mono_keys else pdf.sans, "", 9)
        n_val = len(pdf.multi_cell(width - key_w, 5.6, pdf.t(value), dry_run=True, output="LINES"))
        if pdf.get_y() + max(n_key, n_val, 1) * 5.6 > pdf.page_break_trigger:
            pdf.add_page()
        y0 = pdf.get_y()
        pdf.set_font(pdf.sans, "", 9)
        pdf.set_text_color(*MUTED)
        pdf.set_xy(pdf.l_margin, y0)
        pdf.multi_cell(key_w, 5.6, pdf.t(key), new_x="RIGHT", new_y="TOP", align="L")
        pdf.set_text_color(*INK)
        pdf.set_font(pdf.mono if key in mono_keys else pdf.sans, "", 9)
        pdf.set_xy(pdf.l_margin + key_w, y0)
        pdf.multi_cell(width - key_w, 5.6, pdf.t(value), new_x="LMARGIN", new_y="NEXT", align="L")
        y1 = max(pdf.get_y(), y0 + 5.6)
        pdf.set_y(y1)
        pdf.line(pdf.l_margin, y1, pdf.l_margin + width, y1)


def _reasons(payload: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(marker, sentence) pairs: the plain-English summary shown on screen."""
    layers = payload.get("layers") or {}
    mrz, bio, ela = layers.get("mrz") or {}, layers.get("biometric") or {}, layers.get("ela") or {}
    watch, doc = layers.get("watchlist") or {}, payload.get("document") or {}
    out: List[Tuple[str, str]] = []
    for f in payload.get("flags") or []:
        if f.get("severity") == "INFO":
            continue
        mark = "FAIL" if f.get("severity") in ("CRITICAL", "HIGH") and f.get("layer") != "QUALITY" else "WARN"
        out.append((mark, str(f.get("detail") or f.get("title") or f.get("code"))))
    if payload.get("quality_gate"):
        return out
    if bio.get("status") == "MATCH":
        out.append(("PASS", f"The live face matches the photo on the document ({_pct(bio.get('similarity'))} match)."))
    if mrz.get("mrz_found") and mrz.get("checksum_valid") and not doc.get("is_expired"):
        out.append(("PASS", "Every check digit in the machine-readable zone is valid"
                    + (f"; the document is in date until {_date(doc.get('expiry_date'))}." if doc.get("expiry_date") else ".")))
    pasted = {"GHOST_PORTRAIT_MISMATCH", "GHOST_PORTRAIT_DOUBT", "PHOTO_NOISE_MISMATCH", "PASTED_PATCH",
              "PRINTED_DATE_MISMATCH"}
    if not ela.get("tampered") and not ela.get("error") and not any(f.get("code") in pasted
                                                                    for f in payload.get("flags") or []):
        out.append(("PASS", "No signs of digital editing were found in the document image."))
    if not watch.get("hit") and doc.get("doc_number"):
        out.append(("PASS", "The document number is not on the watchlist."))
    return out


def build_report(payload: Dict[str, Any]) -> bytes:
    pdf = _Report()
    pdf.alias_nb_pages()
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin
    kind = _kind(payload.get("verdict_code") or payload.get("verdict"))
    low_quality = bool(payload.get("quality_gate"))

    # Header band
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, pdf.w, 30, style="F")
    pdf.set_fill_color(*CYAN)
    pdf.rect(0, 30, pdf.w, 1.2, style="F")
    pdf.set_xy(pdf.l_margin, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(pdf.sans, "B", 17)
    pdf.cell(0, 8, "VeriBorder", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(pdf.sans, "", 9)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(0, 6, pdf.t("Identity & Document Verification — Verification Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(36)

    _rows(pdf, [("Scan ID", payload.get("scan_id") or "-"),
                ("Timestamp", _stamp(payload.get("timestamp"))),
                ("Processing time", f"{float(payload.get('processing_time_ms') or 0) / 1000:.1f} s")],
          mono_keys=("Scan ID",))

    # Verdict strip
    pdf.ln(5)
    colour = VERDICT_COLOURS[kind]
    pdf.set_fill_color(*colour)
    y = pdf.get_y()
    pdf.rect(pdf.l_margin, y, width, 22, style="F")
    pdf.set_xy(pdf.l_margin + 6, y + 4)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(pdf.sans, "B", 16)
    label = "CHECK AGAIN — LOW IMAGE QUALITY" if low_quality else VERDICT_LABELS[kind]
    pdf.cell(width - 70, 8, pdf.t(label))
    pdf.set_font(pdf.sans, "B", 12)
    score = payload.get("trust_score")
    pdf.cell(58, 8, pdf.t(f"Trust score {score}/100" if score is not None else "Trust score —"), align="R")
    pdf.set_xy(pdf.l_margin + 6, y + 12.5)
    pdf.set_font(pdf.sans, "", 8.5)
    pdf.cell(width - 12, 5, pdf.t(SUMMARIES["quality" if low_quality else kind]))
    pdf.set_y(y + 22)

    # Reasons and flags
    _section(pdf, "Summary")
    reasons = _reasons(payload)
    if not reasons:
        reasons = [("PASS", "Every check passed.")]
    for mark, text in reasons:
        c = {"FAIL": VERDICT_COLOURS["fake"], "WARN": VERDICT_COLOURS["review"]}.get(mark, VERDICT_COLOURS["real"])
        y0 = pdf.get_y() + 1.4
        pdf.set_fill_color(*c)
        pdf.rect(pdf.l_margin, y0, 2.6, 2.6, style="F")
        pdf.set_xy(pdf.l_margin + 5, pdf.get_y())
        pdf.set_font(pdf.sans, "", 9)
        pdf.set_text_color(*INK)
        pdf.multi_cell(width - 5, 5.4, pdf.t(text), new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.ln(0.8)

    flags = payload.get("flags") or []
    _section(pdf, "Security flags")
    if flags:
        _rows(pdf, [(f"{f.get('code')} ({f.get('severity')})", f.get("detail") or f.get("title") or "") for f in flags],
              key_w=70)
    else:
        pdf.set_font(pdf.sans, "", 9)
        pdf.set_text_color(*MUTED)
        pdf.cell(0, 6, "None.", new_x="LMARGIN", new_y="NEXT")

    layers = payload.get("layers") or {}
    if low_quality:
        _section(pdf, "Image quality check")
        rows = []
        for key, name in (("document", "Document photo"), ("selfie", "Face photo")):
            q = (layers.get("quality") or {}).get(key) or {}
            state = "OK" if q.get("ok", True) else ", ".join(q.get("problems") or ["failed"])
            rows.append((name, f"{state} · sharpness {q.get('sharpness', '-')} (min {q.get('sharpness_min', '-')}) · "
                               f"brightness {q.get('brightness', '-')} (45–235)"))
        _rows(pdf, rows)
        pdf.ln(3)
        pdf.set_font(pdf.sans, "", 8.5)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(width, 5, pdf.t("No authenticity decision was made. Retake or upload a clearer, well-lit photo."))
        return bytes(pdf.output())

    doc = payload.get("document") or {}
    _section(pdf, "Extracted document fields")
    _rows(pdf, [
        ("Full name", (doc.get("full_name") or "Not read").title()),
        ("Document number", doc.get("doc_number") or "Not read"),
        ("Document type", {"VISA": "Visa (MRV-A)", "PASSPORT": "Passport (TD3)", "NATIONAL_ID": "National ID card (TD1)",
                           "DRIVING_LICENCE": "Driving licence"}.get(doc.get("document_type") or "", "-")),
        ("Gender", f"{doc.get('gender')} ({doc.get('sex')})" if doc.get("gender") else "Not read"),
        ("Nationality", doc.get("nationality") or "-"),
        ("Date of birth", _date(doc.get("dob"))),
        ("Expiry date", _date(doc.get("expiry_date")) + (" (expired)" if doc.get("is_expired") else "")),
    ], mono_keys=("Document number",))

    lic = doc.get("licence") or {}
    if lic:
        num = lic.get("number_check")
        _section(pdf, "Licence details")
        _rows(pdf, [
            ("Categories", lic.get("categories") or "Not read"),
            ("Issue date", _date(lic.get("issue_date"))),
            ("Licence number check", "Valid" if num is True else "Mismatch" if num is False else "Not verified"),
        ])

    visa = doc.get("visa") or {}
    if visa and not visa.get("error"):
        _section(pdf, "Visa details")
        _rows(pdf, [
            ("Visa number", visa.get("visa_number") or "Not read"),
            ("Visa type", (visa.get("visa_type") or "Not read")
             + (f" · {visa['visa_type_label']}" if visa.get("visa_type_label") else "")),
            ("Entries", visa.get("entries") or "Not read"),
            ("Duration of stay", f"{visa['stay_duration_days']} days" if visa.get("stay_duration_days") else "Not read"),
            ("Validity", f"{_date(visa.get('valid_from'))} to {_date(visa.get('valid_until'))}"),
            ("Entry validation", (visa.get("entry_status") or "UNKNOWN")
             + (f" · {visa['days_remaining']} days left" if visa.get("days_remaining") is not None else "")),
        ], mono_keys=("Visa number",))

    mrz, ela, bio = layers.get("mrz") or {}, layers.get("ela") or {}, layers.get("biometric") or {}
    meta = layers.get("metadata") or {}
    meta_bits = [meta.get("status") or "Not checked"]
    if meta.get("software"):
        meta_bits.append(f"software: {meta['software']}")
    if meta.get("created"):
        meta_bits.append(f"captured {meta['created']}")
    if meta.get("modified") and meta.get("modified") != meta.get("created"):
        meta_bits.append(f"modified {meta['modified']}")
    meta_text = " · ".join(meta_bits)
    watch, multi = layers.get("watchlist") or {}, layers.get("multiple_identity") or {}
    checks = mrz.get("checksum_details") or {}
    if mrz.get("mrz_unreadable"):
        mrz_text = f"{mrz.get('mrz_type') or 'MRZ'}: found but not readable, new photo needed"
    elif not mrz.get("mrz_found"):
        mrz_text = "No machine-readable zone found"
    else:
        bad = [k.replace("_", " ") for k, v in checks.items() if not v.get("valid")]
        mrz_text = (f"{mrz.get('mrz_type') or 'MRZ'}: " + ("PASS (all check digits valid)" if mrz.get("checksum_valid")
                    else f"FAIL ({', '.join(bad) or 'structure'})"))
    regions = len(ela.get("suspicious_regions") or [])
    ela_text = (f"{'TAMPERING DETECTED' if ela.get('tampered') else 'No edited regions'} · integrity "
                f"{round(float(ela.get('integrity_score') or 0))}/100 · peak/median ratio "
                f"{float(ela.get('peak_median_ratio') or 0):.2f}x · {regions} flagged region(s)")
    bio_text = (f"{bio.get('status') or '-'} · {_pct(bio.get('similarity'))} cosine similarity "
                f"(threshold {_pct(bio.get('threshold'))}) · {bio.get('engine') or '-'}")
    matches = multi.get("matches") or []
    rec = watch.get("record") or {}
    watch_text = ("LISTED" + (f" · {rec.get('reason')}" if rec.get("reason") else "")) if watch.get("hit") else "Not listed"
    dup_text = ("Same face under " + ", ".join(m.get("doc_number") or "?" for m in matches)) if multi.get("hit") \
        else "No other document numbers for this face"

    _section(pdf, "4-layer diagnostic breakdown")
    _rows(pdf, [
        ("L1 ELA forensics", ela_text),
        ("L1 Metadata (EXIF)", meta_text),
        ("Auto-alignment", ("Cropped and straightened (tilt "
                            f"{(layers.get('alignment') or {}).get('skew_degrees')}°)") if (layers.get("alignment") or {}).get("applied")
         else ((layers.get("alignment") or {}).get("reason") or "-")),
        ("L2 MRZ checksum", mrz_text),
        ("L3 Biometric match", bio_text),
        ("L3 Liveness", {"PASS": "Passed", "FAIL": "SPOOF WARNING", "INVALID": "Invalid data"}.get(
            (layers.get("liveness") or {}).get("status"), "Not performed (uploaded photo)")
         + (f" · {(layers.get('liveness') or {}).get('motion_percent')}% motion"
            if (layers.get("liveness") or {}).get("status") in ("PASS", "FAIL") else "")),
        ("L4 Watchlist", watch_text),
        ("L4 Duplicate identity", dup_text),
    ])
    lines = mrz.get("mrz_lines") or []
    if lines:
        pdf.ln(3)
        pdf.set_font(pdf.mono, "", 8)
        pdf.set_text_color(*INK)
        pdf.set_fill_color(241, 245, 249)
        pdf.multi_cell(width, 4.6, pdf.t("\n".join(lines)), border=1, fill=True)

    pdf.ln(4)
    pdf.set_font(pdf.sans, "", 8)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(width, 4.6, pdf.t(payload.get("disclaimer") or ""))
    return bytes(pdf.output())
