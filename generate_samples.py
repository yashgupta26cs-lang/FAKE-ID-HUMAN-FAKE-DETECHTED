"""
VeriBorder - Specimen Test Document Generator
=============================================

Builds ``sample_docs/`` with ten test cases (4 genuine, 6 threats): specimen
passport / visa data pages that look like flatbed scans, plus "live" selfies.

Faces: the seven portraits in ``portraits/`` are synthetic StyleGAN faces
(NVIDIA, CC BY-NC 4.0, see portraits/ATTRIBUTION.md). They are not real people.
No face is drawn. Every document is issued by ICAO's specimen state "Utopia"
(code UTO), carries fictional names and numbers, and is marked SPECIMEN. The
"India / UK / EU / Schengen" names describe the page layout style only.

Nothing in this file decides a verdict. The threats are made the way a forger
would make them (retyped digits, a pasted photo, a spliced stamp, a listed
number, an expired date, a reused face), and the screening engine has to find
them with its own maths.

Generated files
---------------
Genuine
  01_valid_india_passport.jpg      + 01_selfie_valid.jpg    -> REAL
  02_valid_uk_passport.jpg         + 02_selfie_valid.jpg    -> REAL
  03_valid_eu_passport.jpg         + 03_selfie_valid.jpg    -> REAL
  04_valid_travel_visa.jpg         + 01_selfie_valid.jpg    -> REAL
Threats
  05_tampered_dob_passport.jpg     + 02_selfie_valid.jpg    -> FAKE (MRZ check digit + ELA)
  06_swapped_photo_passport.jpg    + 06_selfie_holder.jpg   -> FAKE (ELA + biometric mismatch)
  07_forged_visa_stamp.jpg         + 03_selfie_valid.jpg    -> FAKE (ELA splice)
  08_blacklisted_interpol.jpg      + 08_selfie_holder.jpg   -> FAKE (watchlist P89451203)
  09_expired_passport.jpg          + 09_selfie_holder.jpg   -> FAKE (expired 2022-05-11)
  10_duplicate_identity_passport.jpg + 01_selfie_valid.jpg  -> FAKE (multiple identity, after #01)

Usage
-----
    python generate_samples.py               # writes ./sample_docs
    python generate_samples.py --out DIR
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PORTRAIT_DIR = os.path.join(HERE, "portraits")

DOC_W, DOC_H = 1800, 1260                  # TD3 data page / MRV-A visa, ~125 x 88 mm aspect
SCAN_QUALITY = 88                          # flatbed scanner JPEG quality
EDIT_QUALITY = 95                          # image-editor export quality used by the forger
SCAN_SUBSAMPLING = 2                       # 4:2:0, as most scanners and phones save
SELFIE_SIZE = 720
MRZ_X = 70
MRZ_TOP = 1040

FONT_MONO = [
    "/usr/share/fonts/truetype/ocr-b/OCRB.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "DejaVuSansMono.ttf",
]
FONT_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "DejaVuSans.ttf",
]
FONT_SANS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "DejaVuSans-Bold.ttf",
]
FONT_SERIF_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
] + FONT_SANS_BOLD

INK = (22, 26, 38)
SPECIMEN_RED = (178, 34, 34)

_font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key in _font_cache:
        return _font_cache[key]
    candidates = {"mono": FONT_MONO, "sans": FONT_SANS, "bold": FONT_SANS_BOLD, "serif": FONT_SERIF_BOLD}[kind]
    for path in candidates:
        try:
            f = ImageFont.truetype(path, size)
            _font_cache[key] = f
            return f
        except (OSError, IOError):
            continue
    try:
        f = ImageFont.load_default(size=size)
    except TypeError:
        f = ImageFont.load_default()
    _font_cache[key] = f
    return f


# --------------------------------------------------------------------------- #
# ICAO 9303 check digits (7-3-1 weighting, mod 10)
# --------------------------------------------------------------------------- #
def icao_char_value(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    return 0


def icao_check_digit(data: str) -> str:
    weights = (7, 3, 1)
    return str(sum(icao_char_value(c) * weights[i % 3] for i, c in enumerate(data)) % 10)


def yymmdd(iso: str) -> str:
    y, m, d = iso.split("-")
    return y[2:] + m + d


def human_date(iso: str) -> str:
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    y, m, d = iso.split("-")
    return f"{d} {months[int(m) - 1]} {y}"


def mrz_name(surname: str, given: str) -> str:
    return surname.upper().replace(" ", "<") + "<<" + given.upper().replace(" ", "<")


def build_td3(surname: str, given: str, number: str, nationality: str, dob: str, sex: str,
              expiry: str) -> Tuple[str, str]:
    """Mathematically valid TD3 (passport) MRZ."""
    line1 = ("P<UTO" + mrz_name(surname, given)).ljust(44, "<")[:44]
    doc = number.ljust(9, "<")[:9]
    opt = "<" * 14
    d_cd, b_cd, e_cd = icao_check_digit(doc), icao_check_digit(yymmdd(dob)), icao_check_digit(yymmdd(expiry))
    composite = icao_check_digit(doc + d_cd + yymmdd(dob) + b_cd + yymmdd(expiry) + e_cd + opt + "<")
    line2 = doc + d_cd + nationality + yymmdd(dob) + b_cd + sex + yymmdd(expiry) + e_cd + opt + "<" + composite
    assert len(line1) == 44 and len(line2) == 44
    return line1, line2


def build_mrva(surname: str, given: str, number: str, nationality: str, dob: str, sex: str,
               until: str) -> Tuple[str, str]:
    """Mathematically valid MRV-A (full-size visa) MRZ: no personal-number or composite digit."""
    line1 = ("V<UTO" + mrz_name(surname, given)).ljust(44, "<")[:44]
    doc = number.ljust(9, "<")[:9]
    line2 = (doc + icao_check_digit(doc) + nationality + yymmdd(dob) + icao_check_digit(yymmdd(dob)) + sex
             + yymmdd(until) + icao_check_digit(yymmdd(until))).ljust(44, "<")
    assert len(line1) == 44 and len(line2) == 44
    return line1, line2


# --------------------------------------------------------------------------- #
# Portraits (synthetic StyleGAN faces, see portraits/ATTRIBUTION.md)
# --------------------------------------------------------------------------- #
def load_portrait(key: str) -> Image.Image:
    path = os.path.join(PORTRAIT_DIR, f"person_{key}.png")
    return Image.open(path).convert("RGB")


def id_photo(src: Image.Image, width: int, height: int, warmth: float = 0.0) -> Image.Image:
    """Head-and-shoulders crop at the ICAO 35:45 ratio, printed-photo colour."""
    w, h = src.size
    ratio = width / float(height)
    crop_h = h
    crop_w = int(round(crop_h * ratio))
    x0 = (w - crop_w) // 2
    face = src.crop((x0, 0, x0 + crop_w, crop_h)).resize((width, height), Image.LANCZOS)
    face = face.filter(ImageFilter.UnsharpMask(radius=2, percent=70, threshold=2))
    face = ImageEnhance.Color(face).enhance(0.78)            # dye-sublimation print look
    face = ImageEnhance.Contrast(face).enhance(0.96)
    if warmth:
        arr = np.asarray(face).astype(np.float32)
        arr[..., 0] *= 1 + warmth
        arr[..., 2] *= 1 - warmth
        face = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return face


def live_selfie(src: Image.Image, seed: int, zoom: float, shift: Tuple[float, float],
                angle: float, brightness: float, warmth: float) -> Image.Image:
    """A webcam capture of the same person: new framing, light, colour and sensor noise."""
    rng = np.random.default_rng(seed)
    big = src.resize((SELFIE_SIZE, SELFIE_SIZE), Image.BICUBIC)
    big = big.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=big.getpixel((3, 3)))
    crop = SELFIE_SIZE / zoom
    cx = SELFIE_SIZE / 2 + shift[0] * SELFIE_SIZE
    cy = SELFIE_SIZE / 2 + shift[1] * SELFIE_SIZE
    img = big.crop((int(cx - crop / 2), int(cy - crop / 2), int(cx + crop / 2), int(cy + crop / 2)))
    img = img.resize((SELFIE_SIZE, SELFIE_SIZE), Image.LANCZOS)
    img = ImageEnhance.Brightness(img).enhance(brightness)
    arr = np.asarray(img).astype(np.float32)
    arr[..., 0] *= 1.0 + warmth
    arr[..., 2] *= 1.0 - warmth
    yy, xx = np.mgrid[0:SELFIE_SIZE, 0:SELFIE_SIZE].astype(np.float32) / SELFIE_SIZE
    arr *= (1.0 - 0.18 * ((xx - 0.5) ** 2 + (yy - 0.45) ** 2))[..., None]     # webcam vignette
    arr += rng.normal(0, 3.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- #
# Page artwork: guilloche, microtext, seal, specimen marking, scanner model
# --------------------------------------------------------------------------- #
@dataclass
class Theme:
    name: str
    paper: Tuple[int, int, int]
    ink1: Tuple[int, int, int]                 # main guilloche colour
    ink2: Tuple[int, int, int]                 # second guilloche colour
    ink3: Tuple[int, int, int]                 # rosette / accent
    header: Tuple[int, int, int]               # header text and bands
    band: Tuple[int, int, int]                 # thin top band
    title: str
    subtitle: str


THEMES = {
    "india": Theme("india", (246, 244, 236), (64, 108, 172), (214, 140, 62), (60, 140, 96), (26, 42, 108),
                   (222, 120, 40), "REPUBLIC OF UTOPIA", "PASSPORT  ·  SPECIMEN DATA PAGE"),
    "uk": Theme("uk", (244, 241, 243), (150, 64, 98), (88, 104, 156), (170, 120, 60), (110, 26, 54),
                (110, 26, 54), "UNITED STATES OF UTOPIA", "PASSPORT  ·  PASSEPORT"),
    "eu": Theme("eu", (241, 244, 246), (48, 96, 150), (140, 70, 110), (40, 120, 140), (24, 52, 110),
                (24, 52, 110), "FEDERAL REPUBLIC OF UTOPIA", "PASSPORT  ·  PASSEPORT  ·  REISEPASS"),
    "visa": Theme("visa", (243, 245, 238), (70, 130, 110), (60, 90, 160), (190, 150, 60), (24, 60, 90),
                  (40, 110, 90), "UTOPIA UNION", "UNIFORM VISA  ·  SPECIMEN"),
}


def guilloche(theme: Theme, seed: int) -> Image.Image:
    """Paper colour + fine mathematical line patterns (sine bands and epitrochoid rosettes)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:DOC_H, 0:DOC_W].astype(np.float32)
    page = np.empty((DOC_H, DOC_W, 3), np.float32)
    page[...] = np.array(theme.paper, np.float32)

    def stroke(dist: np.ndarray, width: float = 0.9) -> np.ndarray:
        return np.clip(1.25 - np.abs(dist) / width, 0, 1)

    def ink(mask: np.ndarray, colour: Tuple[int, int, int], strength: float) -> None:
        nonlocal page
        a = (mask * strength)[..., None]
        page = page * (1 - a) + np.array(colour, np.float32) * a

    # Interleaved sine bands across the page (two colours, phase-shifted)
    bands1 = np.zeros((DOC_H, DOC_W), np.float32)
    bands2 = np.zeros((DOC_H, DOC_W), np.float32)
    for k in range(16):
        base = 150 + k * 52
        c1 = base + 22 * np.sin(xx / 61.0 + k * 0.55) + 9 * np.sin(xx / 17.0 + k)
        c2 = base + 26 + 22 * np.sin(xx / 61.0 + k * 0.55 + math.pi) + 9 * np.sin(xx / 19.0 - k)
        bands1 = np.maximum(bands1, stroke(yy - c1))
        bands2 = np.maximum(bands2, stroke(yy - c2))
    ink(bands1, theme.ink1, 0.22)
    ink(bands2, theme.ink2, 0.18)

    # Rosettes (polar guilloche): r = R + A*sin(n*theta) traced as many offset rings
    for (cx, cy, R, n) in ((1440, 560, 230, 14), (330, 1000, 150, 11), (1000, 640, 340, 18)):
        dx, dy = xx - cx, yy - cy
        r = np.sqrt(dx * dx + dy * dy)
        th = np.arctan2(dy, dx)
        ros = np.zeros_like(r)
        for j in range(9):
            target = R * (0.45 + j * 0.07) + 14 * np.sin(n * th + j * 0.7)
            ros = np.maximum(ros, stroke(r - target, 0.8))
        ink(ros * (r < R * 1.15), theme.ink3, 0.20)

    # Fine background hatch to give the paper a printed texture
    hatch = stroke(((xx + yy) % 9.0) - 4.5, 0.45) * 0.5
    ink(hatch, theme.ink1, 0.05)
    page += rng.normal(0, 1.2, page.shape)
    return Image.fromarray(np.clip(page, 0, 255).astype(np.uint8))


def microtext_line(d: ImageDraw.ImageDraw, y: int, text: str, colour: Tuple[int, int, int]) -> None:
    f = font("sans", 11)
    s = (text + "  ") * 40
    d.text((40, y), s[:400], font=f, fill=colour)


def seal(size: int, colour: Tuple[int, int, int], label: str) -> Image.Image:
    """Embossed-looking round seal as an RGBA overlay (outline rings + radial guilloche)."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = size / 2
    for i, r in enumerate((c - 2, c - 10, c - 34)):
        d.ellipse([c - r, c - r, c + r, c + r], outline=colour + (150,), width=2 if i else 3)
    for k in range(72):
        a = k * math.pi / 36
        d.line([(c + (c - 40) * math.cos(a), c + (c - 40) * math.sin(a)),
                (c + (c - 62) * math.cos(a + 0.12), c + (c - 62) * math.sin(a + 0.12))], fill=colour + (110,), width=1)
    f = font("bold", max(10, size // 12))
    tw = d.textlength(label, font=f)
    d.text((c - tw / 2, c - size // 24), label, font=f, fill=colour + (170,))
    return im


def specimen_overlay(page: Image.Image, upto_y: int) -> None:
    """Large diagonal SPECIMEN watermark (kept clear of the MRZ band)."""
    layer = Image.new("RGBA", (DOC_W, upto_y), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font("bold", 190)
    txt = Image.new("RGBA", (1500, 260), (0, 0, 0, 0))
    ImageDraw.Draw(txt).text((10, 10), "SPECIMEN", font=f, fill=SPECIMEN_RED + (34,))
    txt = txt.rotate(18, expand=True, resample=Image.BICUBIC)
    layer.alpha_composite(txt, (int(DOC_W / 2 - txt.width / 2), int(upto_y / 2 - txt.height / 2)))
    del d
    base = page.crop((0, 0, DOC_W, upto_y)).convert("RGBA")
    base.alpha_composite(layer)
    page.paste(base.convert("RGB"), (0, 0))


def scanner(img: Image.Image, seed: int) -> Image.Image:
    """Flatbed-scan model: optics blur, uneven lamp light, slight colour cast, sensor/paper noise."""
    rng = np.random.default_rng(seed)
    img = img.filter(ImageFilter.GaussianBlur(0.65))
    arr = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:DOC_H, 0:DOC_W].astype(np.float32)
    nx, ny = xx / DOC_W - 0.5, yy / DOC_H - 0.5
    light = 1.0 - 0.10 * (nx ** 2 + ny ** 2) * 2.2 - 0.025 * nx + 0.015 * ny   # lamp fall-off
    arr *= light[..., None]
    arr[..., 0] *= 1.012
    arr[..., 2] *= 0.985
    grain = rng.normal(0, 2.6, (DOC_H, DOC_W)).astype(np.float32)
    arr += grain[..., None] + rng.normal(0, 1.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


SCANNED_AT = "2026:11:28 10:14:{:02d}"          # fictional capture time written into the scan EXIF


def scan_exif(seq: int, software: Optional[str] = None, modified: Optional[str] = None) -> bytes:
    """EXIF block of a flatbed scan (fictional scanner). An editor export replaces the
    Software tag and stamps a later modification time, as real editors do."""
    ex = Image.Exif()
    taken = SCANNED_AT.format(seq % 60)
    ex[0x010F] = "Specimen Imaging"           # Make
    ex[0x0110] = "FS-4800 Flatbed"            # Model
    ex[0x0131] = software or "ScanDesk 3.2"   # Software
    ex[0x0132] = modified or taken            # DateTime (last modification)
    ex[0x8769] = {0x9003: taken,             # Exif IFD: DateTimeOriginal
                  0x9004: taken}             #           DateTimeDigitized
    return ex.tobytes()


def save_scan(img: Image.Image, path: str, seq: int = 0) -> None:
    img.convert("RGB").save(path, "JPEG", quality=SCAN_QUALITY, subsampling=SCAN_SUBSAMPLING, optimize=True,
                            exif=scan_exif(seq))


def save_edit(img: Image.Image, path: str, seq: int = 0, software: str = "", modified: str = "") -> None:
    """Export from an image editor: forgers re-save the doctored scan at high quality."""
    img.convert("RGB").save(path, "JPEG", quality=EDIT_QUALITY, subsampling=SCAN_SUBSAMPLING, optimize=True,
                            exif=scan_exif(seq, software, modified))


def reload(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


# --------------------------------------------------------------------------- #
# Document data + layouts
# --------------------------------------------------------------------------- #
@dataclass
class Doc:
    style: str                    # india | uk | eu | visa
    surname: str
    given: str
    number: str
    sex: str
    dob: str
    expiry: str
    issue: str
    place_of_birth: str
    authority: str
    portrait: str                 # person key a..g
    nationality_text: str = "UTOPIAN"
    visa_from: str = ""
    passport_ref: str = ""        # visas: number of the passport the visa is issued in
    seed: int = 1
    layout: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)

    def mrz(self) -> Tuple[str, str]:
        if self.style == "visa":
            return build_mrva(self.surname, self.given, self.number, "UTO", self.dob, self.sex, self.expiry)
        return build_td3(self.surname, self.given, self.number, "UTO", self.dob, self.sex, self.expiry)


def render(doc: Doc, portrait: Optional[Image.Image] = None) -> Image.Image:
    """Render a clean data page (before scanning). Records field boxes in doc.layout."""
    th = THEMES[doc.style]
    page = guilloche(th, doc.seed)
    d = ImageDraw.Draw(page)
    portrait = portrait or load_portrait(doc.portrait)

    # Header
    d.rectangle([0, 0, DOC_W, 14], fill=th.band)
    if doc.style == "india":
        d.rectangle([0, 14, DOC_W, 20], fill=(250, 250, 250))
        d.rectangle([0, 20, DOC_W, 26], fill=(46, 125, 80))
    d.text((90, 46), th.title, font=font("serif", 44), fill=th.header)
    d.text((92, 104), th.subtitle, font=font("sans", 23), fill=th.header)
    sw = d.textlength("SPECIMEN", font=font("bold", 38))
    d.rectangle([DOC_W - 90 - sw - 28, 48, DOC_W - 90, 104], outline=SPECIMEN_RED, width=3)
    d.text((DOC_W - 90 - sw - 14, 54), "SPECIMEN", font=font("bold", 38), fill=SPECIMEN_RED)
    microtext_line(d, 150, f"{th.title} SPECIMEN NOT VALID FOR TRAVEL", tuple(int(c * 0.8) for c in th.ink1))

    # Portrait
    if doc.style == "visa":
        px0, py0, pw, ph = 90, 250, 330, 424
    else:
        px0, py0, pw, ph = 90, 216, 420, 540
    photo = id_photo(portrait, pw, ph, warmth=0.02)
    page.paste(photo, (px0, py0))
    doc.layout["portrait"] = (px0, py0, pw, ph)
    d.rectangle([px0 - 1, py0 - 1, px0 + pw, py0 + ph], outline=(150, 156, 170), width=1)

    # Security overlay across the portrait edge: guilloche arcs + seal (makes photo swaps visible)
    ov = Image.new("RGBA", page.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for k in range(10):
        r = 120 + k * 9
        cx, cy = px0 + pw, py0 + ph
        od.arc([cx - r, cy - r, cx + r, cy + r], 180, 270, fill=th.ink1 + (95,), width=1)
    ov.alpha_composite(seal(190, th.ink3, "UTO"), (px0 + pw - 120, py0 + ph - 120))
    page.paste(Image.alpha_composite(page.convert("RGBA"), ov).convert("RGB"))
    d = ImageDraw.Draw(page)

    # Fields
    lab, val = font("sans", 20), font("bold", 33)

    def fld(x: int, y: int, label: str, value: str, key: Optional[str] = None) -> None:
        d.text((x, y), label, font=lab, fill=tuple(int(c * 0.85) for c in th.header))
        d.text((x, y + 26), value, font=val, fill=INK)
        if key:
            doc.layout[key] = (x - 4, y + 24, int(d.textlength(value, font=val)) + 10, 44)

    if doc.style == "india":
        c1, c2, c3 = 580, 960, 1260
        fld(c1, 200, "Type", "P")
        fld(c2, 200, "Country Code", "UTO")
        fld(c3, 200, "Passport No.", doc.number, "number")
        fld(c1, 290, "Surname", doc.surname)
        fld(c1, 380, "Given Name(s)", doc.given)
        fld(c1, 470, "Nationality", doc.nationality_text)
        fld(c2 + 120, 470, "Sex", doc.sex)
        fld(c1, 560, "Date of Birth", human_date(doc.dob), "dob")
        fld(c1, 650, "Place of Birth", doc.place_of_birth)
        fld(c1, 740, "Place of Issue", doc.authority)
        fld(c1, 830, "Date of Issue", human_date(doc.issue))
        fld(c2 + 120, 830, "Date of Expiry", human_date(doc.expiry), "expiry")
    elif doc.style == "uk":
        c1, c2 = 580, 1120
        fld(c1, 200, "Type/Type", "P")
        fld(c1 + 200, 200, "Code/Code", "UTO")
        fld(c2, 200, "Passport No./Passeport No.", doc.number, "number")
        fld(c1, 290, "Surname/Nom (1)", doc.surname)
        fld(c1, 380, "Given names/Prénoms (2)", doc.given)
        fld(c1, 470, "Nationality/Nationalité (3)", doc.nationality_text)
        fld(c1, 560, "Date of birth/Date de naissance (4)", human_date(doc.dob), "dob")
        fld(c2 + 60, 560, "Sex/Sexe (5)", doc.sex)
        fld(c1, 650, "Place of birth/Lieu de naissance (6)", doc.place_of_birth)
        fld(c1, 740, "Date of issue/Date de délivrance (7)", human_date(doc.issue))
        fld(c2 + 60, 740, "Authority/Autorité (8)", doc.authority)
        fld(c1, 830, "Date of expiry/Date d'expiration (9)", human_date(doc.expiry), "expiry")
    elif doc.style == "eu":
        c1, c2, c3 = 580, 940, 1230
        fld(c1, 200, "1. Type / Type / Typ", "P")
        fld(c2, 200, "2. Code / Code / Kode", "UTO")
        fld(c3, 200, "3. Passport No. / No / Nr.", doc.number, "number")
        fld(c1, 290, "4. Surname / Nom / Name", doc.surname)
        fld(c1, 380, "5. Given names / Prénoms / Vornamen", doc.given)
        fld(c1, 470, "6. Nationality / Nationalité / Staatsangehörigkeit", doc.nationality_text)
        fld(c1, 560, "7. Date of birth / Date de naissance / Geburtstag", human_date(doc.dob), "dob")
        fld(c3 + 80, 560, "8. Sex / Sexe", doc.sex)
        fld(c1, 650, "9. Place of birth / Lieu de naissance", doc.place_of_birth)
        fld(c1, 740, "10. Date of issue / Date de délivrance", human_date(doc.issue))
        fld(c3 - 60, 740, "11. Authority / Autorité", doc.authority)
        fld(c1, 830, "12. Date of expiry / Date d'expiration / Gültig bis", human_date(doc.expiry), "expiry")
    else:  # visa sticker
        c1, c2, c3 = 480, 860, 1240
        fld(c1, 200, "VALID FOR", "UTOPIA UNION STATES")
        fld(c3, 200, "VISA No.", doc.number, "number")
        fld(c1, 290, "FROM", human_date(doc.visa_from))
        fld(c2, 290, "UNTIL", human_date(doc.expiry), "expiry")
        fld(c3, 290, "TYPE OF VISA", "C")
        fld(c1, 380, "DURATION OF STAY", "90 DAYS")
        fld(c2, 380, "No. OF ENTRIES", "MULT")
        fld(c1, 470, "ISSUED IN", doc.authority)
        fld(c2, 470, "ON", human_date(doc.issue))
        fld(c3, 470, "PASSPORT No.", doc.passport_ref)
        fld(c1, 560, "SURNAME, NAME", f"{doc.surname}, {doc.given}")
        fld(c1, 650, "DATE OF BIRTH", human_date(doc.dob), "dob")
        fld(c2, 650, "SEX", doc.sex)
        fld(c1, 740, "REMARKS", "SPECIMEN · TOURISM")

    # Ghost image (secondary portrait)
    if doc.style != "visa":
        gw, gh = 150, 193
        ghost = id_photo(portrait, gw, gh).convert("L")
        ghost = ImageEnhance.Contrast(ghost).enhance(0.45)
        gx, gy = DOC_W - 90 - gw, 760
        region = page.crop((gx, gy, gx + gw, gy + gh))
        page.paste(Image.blend(region, Image.merge("RGB", (ghost, ghost, ghost)), 0.30), (gx, gy))
        d = ImageDraw.Draw(page)
        d.line([(px0, py0 + ph + 70), (px0 + pw, py0 + ph + 70)], fill=(120, 126, 140), width=1)
        d.text((px0, py0 + ph + 78), "Holder's signature", font=font("sans", 18), fill=(110, 116, 130))

    specimen_overlay(page, MRZ_TOP - 60)

    # MRZ (OCR-B style monospace on a clean, slightly lighter band)
    d = ImageDraw.Draw(page)
    band = page.crop((0, MRZ_TOP - 44, DOC_W, DOC_H))
    band = Image.blend(band, Image.new("RGB", band.size, (252, 252, 250)), 0.82)
    page.paste(band, (0, MRZ_TOP - 44))
    d = ImageDraw.Draw(page)
    l1, l2 = doc.mrz()
    fm = font("mono", 58)
    d.text((MRZ_X, MRZ_TOP), l1, font=fm, fill=(18, 18, 22))
    d.text((MRZ_X, MRZ_TOP + 100), l2, font=fm, fill=(18, 18, 22))
    doc.layout["mrz_char_w"] = (int(fm.getlength("0") * 1000), 0, 0, 0)
    return page


# --------------------------------------------------------------------------- #
# Forgeries (each starts from the genuine scan, like a real forger would)
# --------------------------------------------------------------------------- #
def jpeg_cycle(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def forge_dob(scan: Image.Image, doc: Doc, new_dob: str, seed: int) -> Image.Image:
    """Retype one digit of the birth year (printed + MRZ) without fixing the check digit.
    The forger clones paper texture over the old text and pastes the edit back as a patch
    saved from an image editor at a different JPEG quality."""
    rng = np.random.default_rng(seed)
    out = scan.copy()
    th = THEMES[doc.style]

    def retouch(box: Tuple[int, int, int, int], draw_fn) -> None:
        x, y, w, h = box
        x0, y0 = x - 12, y - 10
        patch = out.crop((x0, y0, x0 + w + 24, y0 + h + 20))
        arr = np.asarray(patch).astype(np.float32)
        # clone-stamp: paper colour sampled from the patch border + fresh texture
        border = np.concatenate([arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3)])
        fill = np.median(border, axis=0)
        arr[:] = fill + rng.normal(0, 7.5, arr.shape)
        p = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        draw_fn(ImageDraw.Draw(p))
        p = p.filter(ImageFilter.GaussianBlur(0.5))
        p = jpeg_cycle(p, 97)
        out.paste(p, (x0 + 3, y0 + 3))          # off the 8x8 grid of the original scan

    x, y, w, h = doc.layout["dob"]
    retouch((x, y, w + 30, h), lambda dd: dd.text((16, 12), human_date(new_dob), font=font("bold", 33), fill=INK))

    l2 = doc.mrz()[1]
    forged_l2 = l2[:13] + yymmdd(new_dob) + l2[19:]
    fm = font("mono", 58)
    cw = fm.getlength("0")
    mx = int(MRZ_X + 13 * cw)
    retouch((mx, MRZ_TOP + 98, int(6 * cw), 70),
            lambda dd: dd.text((12 + (MRZ_X + 13 * cw - mx), 12), forged_l2[13:19], font=fm, fill=(18, 18, 22)))
    del th
    return out


def swap_photo(scan: Image.Image, doc: Doc, intruder: Image.Image, seed: int) -> Image.Image:
    """Paste another person's photo over the portrait. The new photo comes from a phone
    camera (fresh sensor noise) and is saved at a different JPEG quality, slightly off-grid."""
    rng = np.random.default_rng(seed)
    x, y, w, h = doc.layout["portrait"]
    photo = id_photo(intruder, w + 6, h + 6, warmth=0.05)
    arr = np.asarray(photo).astype(np.float32) + rng.normal(0, 6.0, (h + 6, w + 6, 3))
    photo = jpeg_cycle(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), 97)
    out = scan.copy()
    out.paste(photo, (x - 3, y - 3))
    d = ImageDraw.Draw(out)
    d.rectangle([x - 4, y - 4, x + w + 3, y + h + 3], outline=(150, 156, 170), width=1)
    return out


def forge_stamp(scan: Image.Image, seed: int) -> Image.Image:
    """Splice an entry stamp lifted from another (heavily compressed) scan onto the page."""
    rng = np.random.default_rng(seed)
    sw, sh = 430, 236
    stamp = Image.new("RGB", (sw, sh), (250, 249, 244))
    sd = ImageDraw.Draw(stamp)
    red, blue = (176, 20, 52), (32, 60, 140)
    sd.rectangle([6, 6, sw - 6, sh - 6], outline=red, width=7)
    sd.rectangle([18, 18, sw - 18, sh - 18], outline=red, width=2)
    sd.text((34, 30), "ENTRY ADMITTED", font=font("bold", 36), fill=red)
    sd.text((34, 92), "PORT 07  ·  GATE 3B  ·  UTO", font=font("bold", 22), fill=blue)
    sd.text((34, 138), "14 NOV 2026", font=font("bold", 38), fill=blue)
    arr = np.asarray(stamp).astype(np.int16) + rng.integers(-38, 38, size=(sh, sw, 3), dtype=np.int16)
    stamp = jpeg_cycle(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), 97)
    stamp = stamp.rotate(-6, resample=Image.BICUBIC, expand=True, fillcolor=(250, 249, 244))
    out = scan.copy()
    out.paste(stamp, (1203, 381))
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
CASES = [
    # file, selfie, expected, group, label, reason
    ("01_valid_india_passport.jpg", "01_selfie_valid.jpg", "REAL", "genuine", "Valid passport (India-style)",
     "Valid MRZ, in date, no edits, face matches"),
    ("02_valid_uk_passport.jpg", "02_selfie_valid.jpg", "REAL", "genuine", "Valid passport (UK-style)",
     "Valid MRZ, in date, no edits, face matches"),
    ("03_valid_eu_passport.jpg", "03_selfie_valid.jpg", "REAL", "genuine", "Valid passport (EU-style)",
     "Valid MRZ, in date, no edits, face matches"),
    ("04_valid_travel_visa.jpg", "01_selfie_valid.jpg", "REAL", "genuine", "Valid travel visa (Schengen-style)",
     "Valid MRV-A visa MRZ for the holder of #01"),
    ("05_tampered_dob_passport.jpg", "02_selfie_valid.jpg", "FAKE", "threat", "Tampered date of birth",
     "Birth year retyped 1985 -> 1988 without fixing the check digit"),
    ("06_swapped_photo_passport.jpg", "06_selfie_holder.jpg", "FAKE", "threat", "Swapped photo",
     "Another person's photo pasted over the portrait"),
    ("07_forged_visa_stamp.jpg", "03_selfie_valid.jpg", "FAKE", "threat", "Forged entry stamp",
     "Entry stamp spliced in from another image"),
    ("08_blacklisted_interpol.jpg", "08_selfie_holder.jpg", "FAKE", "threat", "Watchlisted passport",
     "Passport P89451203 is on the watchlist"),
    ("09_expired_passport.jpg", "09_selfie_holder.jpg", "FAKE", "threat", "Expired passport",
     "Expired on 11 May 2022"),
    ("10_duplicate_identity_passport.jpg", "01_selfie_valid.jpg", "FAKE", "threat", "Duplicate identity (run #1 first)",
     "Same face as #01 under another name and number"),
]


def generate(out_dir: str, portraits_dir: Optional[str] = None) -> Dict[str, dict]:
    """Write all sample documents and selfies into out_dir. portraits_dir overrides ./portraits."""
    global PORTRAIT_DIR
    if portraits_dir:
        PORTRAIT_DIR = portraits_dir
    os.makedirs(out_dir, exist_ok=True)
    P = lambda name: os.path.join(out_dir, name)  # noqa: E731

    docs = {
        "01": Doc("india", "SHARMA", "PRIYA ANJALI", "K4821739", "F", "1992-07-14", "2032-03-09", "2022-03-10",
                  "PUNE", "MUMBAI", "a", seed=101),
        "02": Doc("uk", "HARRINGTON", "JAMES EDWARD", "531947268", "M", "1985-11-23", "2033-06-18", "2023-06-19",
                  "LEEDS", "UTO PASSPORT OFFICE", "b", seed=202),
        "03": Doc("eu", "BECKER", "LENA MARIE", "L7T9C2X58", "F", "1990-02-27", "2031-09-30", "2021-10-01",
                  "BREMEN", "STADT BREMEN", "c", seed=303),
        "04": Doc("visa", "SHARMA", "PRIYA ANJALI", "S00482617", "F", "1992-07-14", "2027-04-30", "2026-10-20",
                  "", "NEW DELHI", "a", visa_from="2026-11-01", passport_ref="K4821739", seed=404),
        "06": Doc("eu", "NOVAK", "ANA KATARINA", "E62018457", "F", "1994-05-08", "2032-01-12", "2022-01-13",
                  "LJUBLJANA", "UE LJUBLJANA", "d", seed=606),
        "08": Doc("uk", "VOLKOV", "DMITRI ANTON", "P89451203", "M", "1979-11-02", "2030-05-19", "2020-05-20",
                  "EASTGATE", "UTO PASSPORT OFFICE", "f", seed=808),
        "09": Doc("eu", "HALVORSEN", "ERIK JOHAN", "U77103548", "M", "1983-04-17", "2022-05-11", "2012-05-12",
                  "BERGEN", "BERGEN POLICE", "g", seed=909),
        "10": Doc("india", "MEHTA", "PRIYA SUNITA", "N55120984", "F", "1991-09-03", "2034-02-01", "2024-02-02",
                  "INDORE", "BHOPAL", "a", seed=1010),
    }

    scans: Dict[str, Image.Image] = {}
    names = {"01": CASES[0][0], "02": CASES[1][0], "03": CASES[2][0], "04": CASES[3][0],
             "08": CASES[7][0], "09": CASES[8][0], "10": CASES[9][0]}
    for key, doc in docs.items():
        page = scanner(render(doc), seed=doc.seed + 7)
        if key in names:
            save_scan(page, P(names[key]), seq=int(key))
            scans[key] = reload(P(names[key]))
        else:
            tmp = io.BytesIO()
            page.save(tmp, "JPEG", quality=SCAN_QUALITY, subsampling=SCAN_SUBSAMPLING)
            tmp.seek(0)
            scans[key] = Image.open(tmp).convert("RGB")

    # 05: DOB forged on the UK-style passport (1985 -> 1988)
    save_edit(forge_dob(scans["02"], docs["02"], "1988-11-23", seed=55), P(CASES[4][0]), seq=2,
              software="Adobe Photoshop 25.3 (Windows)", modified="2026:12:01 22:41:07")
    # 06: photo swap on an EU-style passport (holder d, intruder e)
    save_edit(swap_photo(scans["06"], docs["06"], load_portrait("e"), seed=66), P(CASES[5][0]), seq=6,
              software="GIMP 2.10.36", modified="2026:12:02 01:12:55")
    # 07: spliced entry stamp on the EU-style passport #03
    save_edit(forge_stamp(scans["03"], seed=77), P(CASES[6][0]), seq=3,
              software="Canva", modified="2026:12:03 18:05:30")

    selfies = {
        "01_selfie_valid.jpg": ("a", 11, 1.08, (0.01, 0.02), 2.0, 1.05, 0.03),
        "02_selfie_valid.jpg": ("b", 22, 1.10, (-0.01, 0.01), -1.5, 0.96, 0.02),
        "03_selfie_valid.jpg": ("c", 33, 1.06, (0.0, 0.02), 1.5, 1.04, -0.02),
        "06_selfie_holder.jpg": ("d", 66, 1.09, (0.01, 0.01), -2.0, 1.02, 0.01),
        "08_selfie_holder.jpg": ("f", 88, 1.07, (-0.01, 0.02), 1.0, 0.97, 0.03),
        "09_selfie_holder.jpg": ("g", 99, 1.10, (0.0, 0.01), -1.0, 1.03, 0.0),
    }
    for name, (key, seed, zoom, shift, angle, bright, warm) in selfies.items():
        live_selfie(load_portrait(key), seed, zoom, shift, angle, bright, warm).save(
            P(name), "JPEG", quality=88, subsampling=2)

    manifest = {c[0]: {"selfie": c[1], "expected": c[2], "group": c[3], "label": c[4], "how": c[5]} for c in CASES}
    with open(P("manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VeriBorder specimen test documents")
    parser.add_argument("--out", default=os.path.join(HERE, "sample_docs"), help="output folder")
    parser.add_argument("--portraits", default=None, help="folder with person_a.png ... person_g.png")
    args = parser.parse_args()
    generate(args.out, args.portraits)
    print(f"[VeriBorder] Specimen samples written to {args.out}")
    for c in CASES:
        print(f"  {c[0]:36s} + {c[1]:22s} -> {c[2]}  ({c[5]})")


if __name__ == "__main__":
    main()
