"""Stage 6: the downloadable PDF audit report, built in RAM with ReportLab.

The report leaves out the name and birth date on purpose. It holds the masked number only, so it can
be passed on without passing on somebody's identity.
"""

import base64
import io
import os
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FONTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
pdfmetrics.registerFont(TTFont("Body", os.path.join(FONTS, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", os.path.join(FONTS, "DejaVuSans-Bold.ttf")))

INK = colors.HexColor("#14202b")
MUTED = colors.HexColor("#5a6875")
LINE = colors.HexColor("#d8dfe5")
VERDICT_COLOURS = {"REAL": "#13693f", "CHECK AGAIN": "#8a5a00", "FAKE": "#ab1f2c"}
STATUS_COLOURS = {"PASS": "#13693f", "REVIEW": "#8a5a00", "FAIL": "#ab1f2c", "SKIPPED": "#5a6875"}
WIDTH = A4[0] - 36 * mm - 12      # ReportLab adds 6 points of padding on each side


def _style(size, bold=False, colour=INK, **extra):
    return ParagraphStyle("s", fontName="Body-Bold" if bold else "Body", fontSize=size, leading=size * 1.45,
                          textColor=colour, **extra)


def _text(value, size=9, bold=False, colour=INK, **extra):
    # escape() matters: OCR text can contain '<', which ReportLab would read as markup.
    return Paragraph(escape(str(value)), _style(size, bold, colour, **extra))


def _score_bar(score, colour):
    """A 0-100 bar made of two table cells."""
    filled = max(0.5, min(99.5, score)) / 100.0
    bar = Table([["", ""]], colWidths=[WIDTH * filled, WIDTH * (1 - filled)], rowHeights=[3 * mm])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), colour), ("BACKGROUND", (1, 0), (1, 0), LINE)]))
    return bar


def _module_block(module):
    colour = colors.HexColor(STATUS_COLOURS[module["status"]])
    points = "not scored" if module["score"] is None else "%.1f of %.1f points" % (module["points"],
                                                                                  module["max_points"])
    head = Table([[_text(module["title"], 10.5, True), _text(module["status"], 9, True, colour),
                   _text(points, 8.5, colour=MUTED, alignment=TA_RIGHT)]],
                 colWidths=[WIDTH * 0.5, WIDTH * 0.2, WIDTH * 0.3])
    head.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.6, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 6),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    parts = [head, _text(module["summary"], 9)]
    if module["details"]:
        rows = [[_text(d["label"], 8, colour=MUTED),
                 _text("%s (birth date shown on screen only)" % d["status"].capitalize() if d["private"]
                       else d["value"], 8, colour=INK if d["status"] == "PASS"
                       else colors.HexColor(STATUS_COLOURS[d["status"]]))] for d in module["details"]]
        table = Table(rows, colWidths=[WIDTH * 0.32, WIDTH * 0.68])
        table.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        parts += [Spacer(1, 2 * mm), table]
    parts.append(Spacer(1, 3 * mm))
    return KeepTogether(parts)


def _heatmap(data_url):
    picture = io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))
    image = Image(picture)
    scale = min(110 * mm / image.imageWidth, 80 * mm / image.imageHeight)
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    image.hAlign = "LEFT"
    return image


def _footer(canvas, document):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 11 * mm, "VeriBorder AI · automated screening aid, not an official document check")
    canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, "Page %d" % document.page)
    canvas.restoreState()


def build_report(result):
    """Return the PDF as bytes. `result` is the JSON that /api/screen produced."""
    colour = colors.HexColor(VERDICT_COLOURS[result["verdict"]])
    banner = Table([[_text(result["verdict"], 20, True, colors.white),
                     _text("Trust Score %d / 100" % result["trust_score"], 13, True, colors.white,
                           alignment=TA_RIGHT)]], colWidths=[WIDTH * 0.5, WIDTH * 0.5])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colour), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
    facts = [
        ("Screened at", result["screened_at"].replace("T", " ").replace("+00:00", " UTC")),
        ("Screening ID", result["screening_id"]),
        ("Mode", "Passport" if result["mode"] == "passport" else "General Photo ID"),
        ("Document number", result["fields"]["document_number_masked"] or "Not read"),
        ("Expiry date", result["fields"]["expiry_date"] or "Not read"),
    ]
    fact_table = Table([[_text(k, 8.5, colour=MUTED), _text(v, 8.5)] for k, v in facts],
                       colWidths=[WIDTH * 0.25, WIDTH * 0.75])
    fact_table.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    story = [_text("VeriBorder AI", 15, True), _text("Document screening audit report", 9.5, colour=MUTED),
             Spacer(1, 4 * mm), banner, _score_bar(result["trust_score"], colour), Spacer(1, 3 * mm),
             _text(result["headline"], 10, True), _text(result["score_note"], 8.5, colour=MUTED),
             Spacer(1, 3 * mm), fact_table, Spacer(1, 4 * mm)]
    if result["advice"]:
        story += [_text("How to get a clearer result", 10, True)]
        story += [_text("• " + tip, 9) for tip in result["advice"]] + [Spacer(1, 3 * mm)]
    story += [_module_block(module) for module in result["modules"]]
    if result["ela_heatmap"]:
        story.append(KeepTogether([
            _text("Error level analysis heatmap", 10.5, True), Spacer(1, 1 * mm), _heatmap(result["ela_heatmap"]),
            _text("Dark areas hardly change when the picture is saved again. Bright areas change more. Text is always "
                  "a little brighter. A white frame marks an area that stands out from comparable ones.",
                  8, colour=MUTED), Spacer(1, 4 * mm)]))
    story.append(_text("Images were processed in memory and not stored. A REAL verdict means that these automated "
                       "checks found nothing wrong. It does not prove that a document is genuine.", 8, colour=MUTED))

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=20 * mm, title="VeriBorder AI audit report %s" % result["screening_id"],
                      author="VeriBorder AI").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
