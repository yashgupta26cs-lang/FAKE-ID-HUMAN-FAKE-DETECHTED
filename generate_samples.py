"""
VeriBorder AI - Synthetic Test Document Generator
==================================================

Creates a ``sample_docs/`` folder with fully synthetic passport data pages and
"live" selfies so that every layer of the screening pipeline can be exercised
offline or against a running server.

All people, document numbers and the issuing state ("UTO" - the ICAO 9303
specimen country "Utopia") are fictional. These files are test fixtures for a
demo system and are visibly marked SPECIMEN.

Generated files
---------------
01_valid_passport.jpg          + 01_matching_selfie.jpg      -> CLEAR
02_tampered_dob_passport.jpg   + 02_matching_selfie.jpg      -> REJECT (MRZ checksum + ELA tampering)
03_blacklisted_passport.jpg    + 03_matching_selfie.jpg      -> REJECT (watchlist hit P89451203)
04_expired_passport.jpg        + 04_matching_selfie.jpg      -> REJECT (expired 2023-04-10)
05_impersonator_selfie.jpg     (use with 01_valid_passport)  -> REJECT (biometric mismatch)
06_alias_passport.jpg          (use with 01_matching_selfie, after scanning 01)
                                                             -> REJECT (same face, second passport number)

Usage
-----
    python generate_samples.py            # writes ./sample_docs
    python generate_samples.py --out DIR  # writes to DIR
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DOC_W, DOC_H = 1800, 1240
PORTRAIT_BOX = (90, 250, 590, 900)          # x0, y0, x1, y1 on the data page
MRZ_TOP = 1010
AUTHENTIC_JPEG_QUALITY = 90                  # quality used by the "issuing printer"
SELFIE_W, SELFIE_H = 720, 960

FONT_CANDIDATES_MONO = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/Library/Fonts/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "DejaVuSansMono-Bold.ttf",
]
FONT_CANDIDATES_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "DejaVuSans-Bold.ttf",
]


def load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    """Load the first available TrueType font from a candidate list."""
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# ICAO 9303 check digit math (7-3-1 weighting)
# --------------------------------------------------------------------------- #
def icao_char_value(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    return 0  # '<' filler


def icao_check_digit(data: str) -> str:
    weights = (7, 3, 1)
    total = sum(icao_char_value(c) * weights[i % 3] for i, c in enumerate(data))
    return str(total % 10)


def mrz_name_field(surname: str, given_names: str) -> str:
    sur = surname.upper().replace(" ", "<").replace("-", "<")
    giv = given_names.upper().replace(" ", "<").replace("-", "<")
    return f"{sur}<<{giv}"


def build_td3_mrz(
    issuing_state: str,
    surname: str,
    given_names: str,
    doc_number: str,
    nationality: str,
    dob_yymmdd: str,
    sex: str,
    expiry_yymmdd: str,
    optional_data: str = "",
) -> Tuple[str, str]:
    """Build a mathematically valid ICAO 9303 TD3 (passport) MRZ."""
    line1 = ("P<" + issuing_state + mrz_name_field(surname, given_names)).ljust(44, "<")[:44]
    doc = doc_number.upper().ljust(9, "<")[:9]
    opt = optional_data.upper().ljust(14, "<")[:14]
    doc_cd = icao_check_digit(doc)
    dob_cd = icao_check_digit(dob_yymmdd)
    exp_cd = icao_check_digit(expiry_yymmdd)
    opt_cd = icao_check_digit(opt) if optional_data else "<"
    composite_src = doc + doc_cd + dob_yymmdd + dob_cd + expiry_yymmdd + exp_cd + opt + opt_cd
    composite_cd = icao_check_digit(composite_src)
    line2 = (
        doc + doc_cd + nationality + dob_yymmdd + dob_cd + sex
        + expiry_yymmdd + exp_cd + opt + opt_cd + composite_cd
    )
    assert len(line1) == 44 and len(line2) == 44, (line1, line2)
    return line1, line2


# --------------------------------------------------------------------------- #
# Synthetic face rendering
# --------------------------------------------------------------------------- #
@dataclass
class FaceProfile:
    """Geometric + appearance parameters of a synthetic person."""
    skin: Tuple[int, int, int]          # BGR
    hair: Tuple[int, int, int]          # BGR
    shirt: Tuple[int, int, int]         # BGR
    face_w: float = 0.30                # half-width as fraction of canvas width
    face_h: float = 0.36                # half-height as fraction of canvas height
    eye_y: float = -0.10                # eye line, relative to face centre (x face_h)
    eye_gap: float = 0.40               # eye centre offset (x face_w)
    eye_size: float = 0.20              # eye half-width (x face_w)
    brow_lift: float = 0.13             # brow height above eye (x face_h)
    brow_tilt: float = 0.0              # radians-ish tilt factor
    nose_len: float = 0.28              # nose length (x face_h)
    nose_w: float = 0.16                # nose half-width (x face_w)
    mouth_y: float = 0.45               # mouth line (x face_h)
    mouth_w: float = 0.36               # mouth half-width (x face_w)
    lip: Tuple[int, int, int] = (70, 70, 150)
    hair_style: str = "short"           # short | long | bald | curly | sidepart
    beard: bool = False
    glasses: bool = False
    jaw: float = 1.0                    # >1 square jaw, <1 narrow chin
    moles: List[Tuple[float, float]] = field(default_factory=list)


def _blend_ellipse(canvas: np.ndarray, center, axes, angle, color, blur: int = 0, alpha: float = 1.0):
    """Draw a soft-edged filled ellipse onto a float canvas."""
    mask = np.zeros(canvas.shape[:2], dtype=np.float32)
    cv2.ellipse(mask, (int(center[0]), int(center[1])), (max(1, int(axes[0])), max(1, int(axes[1]))),
                angle, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
    if blur > 0:
        k = blur * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    mask = (mask * alpha)[..., None]
    canvas[:] = canvas * (1.0 - mask) + np.array(color, dtype=np.float32) * mask


def render_face(profile: FaceProfile, width: int, height: int, background: np.ndarray,
                scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Render a frontal synthetic face (BGR uint8) on top of the given background."""
    canvas = background.astype(np.float32).copy()
    p = profile
    cx = width * (0.5 + dx)
    cy = height * (0.50 + dy)
    fw = width * p.face_w * scale
    fh = height * p.face_h * scale

    # Shoulders & neck
    _blend_ellipse(canvas, (cx, cy + fh * 1.95), (fw * 2.3, fh * 0.95), 0, p.shirt, blur=3)
    neck_col = tuple(int(c * 0.82) for c in p.skin)
    _blend_ellipse(canvas, (cx, cy + fh * 0.95), (fw * 0.50, fh * 0.55), 0, neck_col, blur=3)

    # Long hair behind the head
    if p.hair_style == "long":
        _blend_ellipse(canvas, (cx, cy + fh * 0.25), (fw * 1.28, fh * 1.25), 0, p.hair, blur=4)
    if p.hair_style == "curly":
        for i in range(14):
            ang = math.pi * (i / 13.0)
            hx = cx - math.cos(ang) * fw * 1.05
            hy = cy - math.sin(ang) * fh * 0.95 - fh * 0.05
            _blend_ellipse(canvas, (hx, hy), (fw * 0.33, fh * 0.30), 0, p.hair, blur=2)

    # Head (jaw shaping with two ellipses)
    _blend_ellipse(canvas, (cx, cy), (fw, fh), 0, p.skin, blur=3)
    _blend_ellipse(canvas, (cx, cy + fh * 0.30), (fw * 0.92 * p.jaw, fh * 0.72), 0, p.skin, blur=3)

    # Volumetric shading confined to the head: darker temples/cheek edges, lit nose bridge
    head_mask = np.zeros(canvas.shape[:2], dtype=np.float32)
    cv2.ellipse(head_mask, (int(cx), int(cy)), (int(fw), int(fh)), 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
    cv2.ellipse(head_mask, (int(cx), int(cy + fh * 0.30)), (int(fw * 0.92 * p.jaw), int(fh * 0.72)),
                0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
    head_mask = cv2.GaussianBlur(head_mask, (7, 7), 0)
    yy, xx = np.mgrid[0:canvas.shape[0], 0:canvas.shape[1]].astype(np.float32)
    nx = (xx - cx) / max(fw, 1.0)
    ny = (yy - cy) / max(fh, 1.0)
    light = 1.0 - 0.30 * np.clip(nx ** 2, 0, 1.2) - 0.10 * np.clip(ny, 0, 1.2) ** 2
    shading = 1.0 - head_mask * (1.0 - light)
    canvas *= shading[..., None]
    shade = tuple(int(c * 0.80) for c in p.skin)

    # Ears
    _blend_ellipse(canvas, (cx - fw * 1.0, cy - fh * 0.02), (fw * 0.12, fh * 0.17), 0, shade, blur=2)
    _blend_ellipse(canvas, (cx + fw * 1.0, cy - fh * 0.02), (fw * 0.12, fh * 0.17), 0, shade, blur=2)

    # Hair on top
    if p.hair_style in ("short", "long", "sidepart"):
        _blend_ellipse(canvas, (cx, cy - fh * 0.62), (fw * 1.06, fh * 0.52), 0, p.hair, blur=3)
        _blend_ellipse(canvas, (cx, cy - fh * 0.30), (fw * 0.86, fh * 0.20), 0, p.skin, blur=3)
        if p.hair_style == "sidepart":
            _blend_ellipse(canvas, (cx - fw * 0.35, cy - fh * 0.42), (fw * 0.65, fh * 0.20), -12, p.hair, blur=3)
    elif p.hair_style == "curly":
        _blend_ellipse(canvas, (cx, cy - fh * 0.70), (fw * 1.02, fh * 0.42), 0, p.hair, blur=2)
    elif p.hair_style == "bald":
        hl = tuple(min(255, int(c * 1.10)) for c in p.skin)
        _blend_ellipse(canvas, (cx - fw * 0.20, cy - fh * 0.62), (fw * 0.35, fh * 0.18), 0, hl, blur=10, alpha=0.6)

    # Eyes, brows
    ey = cy + p.eye_y * fh
    for side in (-1, 1):
        ex = cx + side * p.eye_gap * fw
        ew = p.eye_size * fw
        socket = tuple(int(c * 0.72) for c in p.skin)
        _blend_ellipse(canvas, (ex, ey), (ew * 1.35, ew * 0.85), 0, socket, blur=5, alpha=0.9)
        _blend_ellipse(canvas, (ex, ey), (ew, ew * 0.48), 0, (235, 235, 235), blur=1)
        _blend_ellipse(canvas, (ex, ey), (ew * 0.45, ew * 0.45), 0, (40, 45, 60), blur=1)
        _blend_ellipse(canvas, (ex, ey), (ew * 0.20, ew * 0.20), 0, (10, 10, 10), blur=0)
        by = ey - p.brow_lift * fh
        tilt = p.brow_tilt * side * 14.0
        _blend_ellipse(canvas, (ex, by), (ew * 1.30, ew * 0.22), tilt, tuple(int(c * 0.7) for c in p.hair), blur=1)

    # Glasses
    if p.glasses:
        for side in (-1, 1):
            ex = int(cx + side * p.eye_gap * fw)
            cv2.ellipse(canvas, (ex, int(ey)), (int(p.eye_size * fw * 1.55), int(p.eye_size * fw * 1.10)),
                        0, 0, 360, (25, 25, 25), max(2, int(fw * 0.03)), lineType=cv2.LINE_AA)
        cv2.line(canvas, (int(cx - p.eye_gap * fw + p.eye_size * fw * 1.55), int(ey)),
                 (int(cx + p.eye_gap * fw - p.eye_size * fw * 1.55), int(ey)), (25, 25, 25),
                 max(2, int(fw * 0.03)), lineType=cv2.LINE_AA)

    # Nose
    nose_top = ey + fh * 0.05
    nose_bot = ey + p.nose_len * fh + fh * 0.05
    nshade = tuple(int(c * 0.78) for c in p.skin)
    _blend_ellipse(canvas, (cx + fw * 0.05, (nose_top + nose_bot) / 2), (p.nose_w * fw * 0.35, (nose_bot - nose_top) / 2),
                   0, nshade, blur=6, alpha=0.8)
    _blend_ellipse(canvas, (cx, nose_bot), (p.nose_w * fw, p.nose_w * fw * 0.45), 0, nshade, blur=4)
    for side in (-1, 1):
        _blend_ellipse(canvas, (cx + side * p.nose_w * fw * 0.45, nose_bot + fh * 0.01),
                       (p.nose_w * fw * 0.22, p.nose_w * fw * 0.13), 0, (40, 45, 70), blur=1)

    # Mouth
    my = cy + p.mouth_y * fh
    _blend_ellipse(canvas, (cx, my), (p.mouth_w * fw, fh * 0.055), 0, p.lip, blur=2)
    _blend_ellipse(canvas, (cx, my), (p.mouth_w * fw * 0.92, fh * 0.012), 0, (30, 30, 70), blur=1)

    # Beard
    if p.beard:
        _blend_ellipse(canvas, (cx, cy + fh * 0.72), (fw * 0.75 * p.jaw, fh * 0.30), 0, p.hair, blur=6, alpha=0.85)
        _blend_ellipse(canvas, (cx, my), (p.mouth_w * fw, fh * 0.05), 0, p.lip, blur=2)

    # Moles / marks
    for (mx, my2) in p.moles:
        _blend_ellipse(canvas, (cx + mx * fw, cy + my2 * fh), (fw * 0.03, fw * 0.03), 0, (35, 45, 70), blur=1)

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (3, 3), 0)


def portrait_background(w: int, h: int) -> np.ndarray:
    """Uniform light studio backdrop required by ICAO photo standards."""
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:] = (236, 230, 222)
    return bg


def selfie_background(w: int, h: int, seed: int) -> np.ndarray:
    """A soft, slightly textured indoor background for webcam selfies."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.array(rng.integers(120, 190, size=3), dtype=np.float32)
    grad = (xx / w * 30.0 - yy / h * 25.0)[..., None]
    bg = base[None, None, :] + grad
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    return bg


def make_selfie(profile: FaceProfile, seed: int, angle: float, brightness: float,
                scale: float, dx: float, dy: float) -> np.ndarray:
    """Render a 'live webcam' capture of the person: new pose, light and sensor noise."""
    rng = np.random.default_rng(seed)
    bg = selfie_background(SELFIE_W, SELFIE_H, seed)
    img = render_face(profile, SELFIE_W, SELFIE_H, bg, scale=scale, dx=dx, dy=dy)
    m = cv2.getRotationMatrix2D((SELFIE_W / 2, SELFIE_H / 2), angle, 1.0)
    img = cv2.warpAffine(img, m, (SELFIE_W, SELFIE_H), borderMode=cv2.BORDER_REFLECT)
    img = cv2.convertScaleAbs(img, alpha=1.0, beta=brightness)
    noise = rng.normal(0, 3.0, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


# --------------------------------------------------------------------------- #
# Passport data page rendering
# --------------------------------------------------------------------------- #
@dataclass
class PassportSpec:
    surname: str
    given_names: str
    doc_number: str
    nationality: str
    sex: str
    dob: str          # YYYY-MM-DD
    expiry: str       # YYYY-MM-DD
    issue: str        # YYYY-MM-DD
    place_of_birth: str
    profile: FaceProfile


def yymmdd(iso: str) -> str:
    y, m, d = iso.split("-")
    return y[2:] + m + d


def human_date(iso: str) -> str:
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    y, m, d = iso.split("-")
    return f"{d} {months[int(m) - 1]} {y}"


def security_background(w: int, h: int) -> np.ndarray:
    """Guilloche-style background print (smooth, low-frequency waves)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.empty((h, w, 3), dtype=np.float32)
    base[..., 0] = 226 + 10 * np.sin(xx / 61.0) * np.cos(yy / 83.0)   # B
    base[..., 1] = 236 + 8 * np.sin((xx + yy) / 97.0)                 # G
    base[..., 2] = 238 + 6 * np.cos((xx - yy) / 113.0)                # R
    # Rosette rings
    for cxr, cyr in ((1450, 520), (1150, 760)):
        r = np.sqrt((xx - cxr) ** 2 + (yy - cyr) ** 2)
        ring = (np.sin(r / 9.0) > 0.92).astype(np.float32)
        ring = cv2.GaussianBlur(ring, (5, 5), 0)
        base -= ring[..., None] * np.array([18, 10, 4], dtype=np.float32) * (r < 260)[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def render_passport(spec: PassportSpec, mrz_lines: Tuple[str, str],
                    visual_dob_override: str | None = None) -> Image.Image:
    """Render a TD3 passport data page as a PIL RGB image."""
    bg_bgr = security_background(DOC_W, DOC_H)
    # Portrait
    x0, y0, x1, y1 = PORTRAIT_BOX
    pw, ph = x1 - x0, y1 - y0
    portrait = render_face(spec.profile, pw, ph, portrait_background(pw, ph), scale=0.88, dy=0.0)
    bg_bgr[y0:y1, x0:x1] = portrait
    cv2.rectangle(bg_bgr, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (90, 70, 50), 3)

    img = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)

    f_title = load_font(FONT_CANDIDATES_SANS, 54)
    f_sub = load_font(FONT_CANDIDATES_SANS, 30)
    f_label = load_font(FONT_CANDIDATES_SANS, 22)
    f_value = load_font(FONT_CANDIDATES_SANS, 36)
    f_mrz = load_font(FONT_CANDIDATES_MONO, 58)
    f_spec = load_font(FONT_CANDIDATES_SANS, 26)

    # Header band
    d.rectangle([0, 0, DOC_W, 150], fill=(22, 52, 96))
    d.text((90, 30), "REPUBLIC OF UTOPIA", font=f_title, fill=(240, 220, 150))
    d.text((90, 98), "PASSPORT  /  PASSEPORT  /  PASAPORTE", font=f_sub, fill=(220, 228, 240))
    d.text((1380, 40), "SPECIMEN", font=f_title, fill=(200, 70, 70))
    d.text((1380, 104), "SYNTHETIC TEST DOCUMENT", font=f_spec, fill=(230, 200, 200))

    def field_(x, y, label, value):
        d.text((x, y), label, font=f_label, fill=(80, 90, 110))
        d.text((x, y + 28), value, font=f_value, fill=(15, 20, 35))

    dob_text = human_date(visual_dob_override or spec.dob)
    col1, col2, col3 = 660, 1060, 1400
    field_(col1, 190, "Type / Type", "P")
    field_(col2, 190, "Code / Code", "UTO")
    field_(col3, 190, "Passport No. / No. du passeport", spec.doc_number)
    field_(col1, 290, "Surname / Nom", spec.surname.upper())
    field_(col1, 390, "Given names / Prenoms", spec.given_names.upper())
    field_(col1, 490, "Nationality / Nationalite", "UTOPIAN")
    field_(col1, 590, "Date of birth / Date de naissance", dob_text)
    field_(col2 + 200, 590, "Sex / Sexe", spec.sex)
    field_(col1, 690, "Place of birth / Lieu de naissance", spec.place_of_birth.upper())
    field_(col1, 790, "Date of issue / Date de delivrance", human_date(spec.issue))
    field_(col1, 890, "Date of expiry / Date d'expiration", human_date(spec.expiry))
    field_(col2 + 200, 790, "Authority / Autorite", "MIN. OF INTERIOR")

    # Signature line under portrait
    d.line([(x0, y1 + 50), (x1, y1 + 50)], fill=(60, 60, 80), width=2)
    d.text((x0, y1 + 58), "Holder's signature", font=f_label, fill=(80, 90, 110))

    # MRZ clear zone
    d.rectangle([0, MRZ_TOP - 25, DOC_W, DOC_H], fill=(250, 250, 248))
    d.text((70, MRZ_TOP), mrz_lines[0], font=f_mrz, fill=(10, 10, 10))
    d.text((70, MRZ_TOP + 100), mrz_lines[1], font=f_mrz, fill=(10, 10, 10))
    return img


def save_jpeg(img: Image.Image, path: str, quality: int) -> None:
    img.convert("RGB").save(path, "JPEG", quality=quality, subsampling=0, optimize=True)


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def forge_dob(authentic: Image.Image, spec: PassportSpec, forged_dob: str,
              authentic_lines: Tuple[str, str]) -> Tuple[Image.Image, Tuple[str, str]]:
    """
    Simulate a Photoshop-style forgery on an already-issued (JPEG) passport:
      * re-type the visual DOB with a new year,
      * overwrite the six DOB digits in MRZ line 2 WITHOUT recomputing the check digit,
      * splice in a high-contrast 'entry stamp' that was compressed at a different quality.
    """
    forged = authentic.copy()
    d = ImageDraw.Draw(forged)
    f_value = load_font(FONT_CANDIDATES_SANS, 36)
    f_mrz = load_font(FONT_CANDIDATES_MONO, 58)

    # 1) Visual zone DOB: paint a flat patch and type the new date
    d.rectangle([657, 615, 1000, 662], fill=(236, 238, 241))
    d.text((660, 618), human_date(forged_dob), font=f_value, fill=(15, 20, 35))

    # 2) MRZ: replace DOB digits only (positions 13..18 of line 2)
    line2 = authentic_lines[1]
    new_line2 = line2[:13] + yymmdd(forged_dob) + line2[19:]
    char_w = f_mrz.getlength("M")
    mx = 70 + 13 * char_w
    my = MRZ_TOP + 100
    d.rectangle([int(mx) - 2, my - 4, int(mx + 6 * char_w) + 2, my + 72], fill=(250, 250, 248))
    d.text((mx, my), new_line2[13:19], font=f_mrz, fill=(10, 10, 10))

    # 3) Spliced visa / entry stamp from another source at a different JPEG quality
    stamp = Image.new("RGB", (390, 210), (255, 255, 255))
    sd = ImageDraw.Draw(stamp)
    f_stamp = load_font(FONT_CANDIDATES_SANS, 34)
    f_stamp_s = load_font(FONT_CANDIDATES_SANS, 22)
    rng = np.random.default_rng(2024)
    sd.rounded_rectangle([6, 6, 384, 204], radius=24, outline=(200, 20, 30), width=7)
    sd.text((30, 26), "ENTRY  ADMITTED", font=f_stamp, fill=(200, 20, 30))
    sd.text((30, 86), "PORT: 07   GATE 3B", font=f_stamp_s, fill=(30, 30, 160))
    sd.text((30, 124), "12 NOV 2026", font=f_stamp, fill=(30, 30, 160))
    stamp_np = np.asarray(stamp).astype(np.int16)
    stamp_np += rng.integers(-40, 40, size=stamp_np.shape, dtype=np.int16)   # ink texture
    stamp = Image.fromarray(np.clip(stamp_np, 0, 255).astype(np.uint8))
    stamp = jpeg_roundtrip(stamp, 55)
    forged.paste(stamp, (1293, 645))   # deliberately not aligned to the 8x8 JPEG grid
    return forged, (authentic_lines[0], new_line2)


# --------------------------------------------------------------------------- #
# Personas
# --------------------------------------------------------------------------- #
def personas() -> Dict[str, FaceProfile]:
    return {
        "mercer": FaceProfile(skin=(150, 175, 215), hair=(30, 50, 90), shirt=(120, 60, 40),
                              face_w=0.30, face_h=0.36, eye_y=-0.10, eye_gap=0.40, eye_size=0.20,
                              nose_len=0.26, mouth_y=0.46, mouth_w=0.34, hair_style="long",
                              lip=(80, 80, 170), moles=[(0.45, 0.25)]),
        "duval": FaceProfile(skin=(120, 150, 190), hair=(25, 25, 30), shirt=(60, 60, 60),
                             face_w=0.33, face_h=0.35, eye_y=-0.14, eye_gap=0.44, eye_size=0.17,
                             nose_len=0.34, nose_w=0.20, mouth_y=0.50, mouth_w=0.30,
                             hair_style="short", beard=True, jaw=1.12, brow_tilt=0.5),
        "volkov": FaceProfile(skin=(105, 140, 175), hair=(60, 60, 70), shirt=(40, 40, 110),
                              face_w=0.31, face_h=0.38, eye_y=-0.08, eye_gap=0.38, eye_size=0.16,
                              nose_len=0.32, nose_w=0.18, mouth_y=0.52, mouth_w=0.28,
                              hair_style="bald", glasses=True, jaw=1.05, brow_tilt=-0.4),
        "okafor": FaceProfile(skin=(70, 95, 130), hair=(15, 15, 20), shirt=(50, 120, 50),
                              face_w=0.29, face_h=0.37, eye_y=-0.11, eye_gap=0.42, eye_size=0.21,
                              nose_len=0.27, nose_w=0.24, mouth_y=0.47, mouth_w=0.38,
                              hair_style="curly", lip=(60, 60, 110), jaw=0.95),
        "impostor": FaceProfile(skin=(135, 165, 205), hair=(40, 90, 150), shirt=(150, 120, 30),
                                face_w=0.34, face_h=0.33, eye_y=-0.16, eye_gap=0.36, eye_size=0.15,
                                nose_len=0.36, nose_w=0.15, mouth_y=0.55, mouth_w=0.25,
                                hair_style="sidepart", glasses=True, beard=True, jaw=1.18,
                                brow_tilt=0.8, moles=[(-0.40, 0.10)]),
    }


# --------------------------------------------------------------------------- #
# Main generation routine
# --------------------------------------------------------------------------- #
def generate(out_dir: str) -> Dict[str, dict]:
    os.makedirs(out_dir, exist_ok=True)
    P = personas()
    manifest: Dict[str, dict] = {}

    specs = {
        "01": PassportSpec("MERCER", "ELENA SOFIA", "U31842076", "UTO", "F",
                           "1990-03-14", "2031-08-15", "2021-08-16", "PORT HAVEN", P["mercer"]),
        "02": PassportSpec("DUVAL", "ADRIAN LUC", "U58201937", "UTO", "M",
                           "1985-06-22", "2032-02-10", "2022-02-11", "NORTHMARCH", P["duval"]),
        "03": PassportSpec("VOLKOV", "DMITRI ANTON", "P89451203", "UTO", "M",
                           "1979-11-02", "2030-05-19", "2020-05-20", "EASTGATE", P["volkov"]),
        "04": PassportSpec("OKAFOR", "CHIDI EMEKA", "U77103548", "UTO", "M",
                           "1988-09-30", "2023-04-10", "2013-04-11", "LAKESIDE", P["okafor"]),
        "06": PassportSpec("MERCIER", "HELENA S", "U90462318", "UTO", "F",
                           "1991-03-14", "2033-01-20", "2023-01-21", "RIVERBEND", P["mercer"]),
    }

    def mrz_for(s: PassportSpec) -> Tuple[str, str]:
        return build_td3_mrz("UTO", s.surname, s.given_names, s.doc_number, s.nationality,
                             yymmdd(s.dob), s.sex, yymmdd(s.expiry))

    # 01 - valid passport (single, uniform JPEG compression)
    l01 = mrz_for(specs["01"])
    save_jpeg(render_passport(specs["01"], l01), os.path.join(out_dir, "01_valid_passport.jpg"),
              AUTHENTIC_JPEG_QUALITY)
    manifest["01_valid_passport.jpg"] = {"selfie": "01_matching_selfie.jpg", "expected": "CLEAR",
                                         "mrz": list(l01)}

    # 02 - tampered DOB + spliced stamp
    l02 = mrz_for(specs["02"])
    authentic02 = jpeg_roundtrip(render_passport(specs["02"], l02), AUTHENTIC_JPEG_QUALITY)
    forged02, l02_forged = forge_dob(authentic02, specs["02"], "1995-06-22", l02)
    save_jpeg(forged02, os.path.join(out_dir, "02_tampered_dob_passport.jpg"), AUTHENTIC_JPEG_QUALITY)
    manifest["02_tampered_dob_passport.jpg"] = {"selfie": "02_matching_selfie.jpg", "expected": "REJECT",
                                                "mrz": list(l02_forged),
                                                "note": "DOB changed 1985 -> 1995 without fixing check digit"}

    # 03 - blacklisted passport number with valid checksums
    l03 = mrz_for(specs["03"])
    save_jpeg(render_passport(specs["03"], l03), os.path.join(out_dir, "03_blacklisted_passport.jpg"),
              AUTHENTIC_JPEG_QUALITY)
    manifest["03_blacklisted_passport.jpg"] = {"selfie": "03_matching_selfie.jpg", "expected": "REJECT",
                                               "mrz": list(l03)}

    # 04 - expired passport
    l04 = mrz_for(specs["04"])
    save_jpeg(render_passport(specs["04"], l04), os.path.join(out_dir, "04_expired_passport.jpg"),
              AUTHENTIC_JPEG_QUALITY)
    manifest["04_expired_passport.jpg"] = {"selfie": "04_matching_selfie.jpg", "expected": "REJECT",
                                           "mrz": list(l04)}

    # 06 - bonus: same face as 01 on a different passport number (multiple identities)
    l06 = mrz_for(specs["06"])
    save_jpeg(render_passport(specs["06"], l06), os.path.join(out_dir, "06_alias_passport.jpg"),
              AUTHENTIC_JPEG_QUALITY)
    manifest["06_alias_passport.jpg"] = {"selfie": "01_matching_selfie.jpg", "expected": "REJECT",
                                         "mrz": list(l06),
                                         "note": "scan 01 first; same face, different passport number"}

    # Selfies (live captures with new pose / lighting / sensor noise)
    selfies = {
        "01_matching_selfie.jpg": (P["mercer"], 11, 2.5, 12, 0.80, 0.01, -0.02),
        "02_matching_selfie.jpg": (P["duval"], 22, -2.0, -8, 0.82, -0.01, 0.00),
        "03_matching_selfie.jpg": (P["volkov"], 33, 1.5, 6, 0.78, 0.02, -0.01),
        "04_matching_selfie.jpg": (P["okafor"], 44, -1.5, 10, 0.81, 0.00, 0.01),
        "05_impersonator_selfie.jpg": (P["impostor"], 55, 1.0, 0, 0.80, 0.00, -0.01),
    }
    for name, (prof, seed, angle, bright, scale, dx, dy) in selfies.items():
        img = make_selfie(prof, seed, angle, bright, scale, dx, dy)
        cv2.imwrite(os.path.join(out_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    manifest["05_impersonator_selfie.jpg"] = {"document": "01_valid_passport.jpg", "expected": "REJECT"}

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VeriBorder AI synthetic test documents")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs"),
                        help="output directory (default: ./sample_docs)")
    args = parser.parse_args()
    manifest = generate(args.out)
    print(f"[VeriBorder] Synthetic samples written to: {args.out}")
    for fname, meta in manifest.items():
        print(f"  - {fname:32s} expected={meta.get('expected')}")
    print("\nTest pairs (document + selfie -> expected verdict):")
    print("  01_valid_passport.jpg        + 01_matching_selfie.jpg     -> CLEAR")
    print("  02_tampered_dob_passport.jpg + 02_matching_selfie.jpg     -> REJECT (MRZ checksum + ELA)")
    print("  03_blacklisted_passport.jpg  + 03_matching_selfie.jpg     -> REJECT (watchlist)")
    print("  04_expired_passport.jpg      + 04_matching_selfie.jpg     -> REJECT (expired)")
    print("  01_valid_passport.jpg        + 05_impersonator_selfie.jpg -> REJECT (biometric mismatch)")
    print("  06_alias_passport.jpg        + 01_matching_selfie.jpg     -> REJECT (multiple identities; scan 01 first)")


if __name__ == "__main__":
    main()
