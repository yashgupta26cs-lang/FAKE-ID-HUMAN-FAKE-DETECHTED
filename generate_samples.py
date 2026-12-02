"""
VeriBorder - Specimen Test Document Generator
=============================================

Builds ``sample_docs/`` with five test cases: specimen passport data pages that
carry real portrait photographs, plus matching or mismatching "live" selfies.

Portraits are downloaded from randomuser.me (the demo avatar service). They are
fetched at build/start-up time and are NOT stored in the repository. Everything
else - names, document numbers, the issuing state "UTO" (ICAO's specimen country
"Utopia") - is fictional, and every page is marked SPECIMEN.

Generated files
---------------
01_valid_passport.jpg         + 01_matching_selfie.jpg      -> REAL (verified)
02_tampered_dob_passport.jpg  + 01_matching_selfie.jpg      -> FAKE (MRZ checksum + ELA splice)
03_blacklisted_passport.jpg   + 03_matching_selfie.jpg      -> FAKE (watchlist P89451203)
04_expired_passport.jpg       + 04_matching_selfie.jpg      -> FAKE (expired 2022-05-11)
01_valid_passport.jpg         + 05_impersonator_selfie.jpg  -> FAKE (biometric mismatch)

Usage
-----
    python generate_samples.py                    # downloads portraits, writes ./sample_docs
    python generate_samples.py --out DIR          # custom output folder
    python generate_samples.py --portraits DIR    # use local copies (women_44.jpg, men_32.jpg, ...)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DOC_W, DOC_H = 1800, 1260                 # TD3 data page, ~125 x 88 mm aspect
PORTRAIT_BOX = (96, 236, 516, 776)        # x0, y0, x1, y1 (35 x 45 mm ICAO ratio)
MRZ_TOP = 1026
MRZ_X = 72
AUTHENTIC_JPEG_QUALITY = 90
SELFIE_SIZE = 720

PORTRAIT_URLS = {
    "women_44": "https://randomuser.me/api/portraits/women/44.jpg",
    "men_32": "https://randomuser.me/api/portraits/men/32.jpg",
    "men_75": "https://randomuser.me/api/portraits/men/75.jpg",
    "women_68": "https://randomuser.me/api/portraits/women/68.jpg",
}
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) VeriBorderSampleGenerator/2.0"

FONT_MONO = [
    "/usr/share/fonts/truetype/ocr-b/OCRB.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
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

INK = (15, 23, 42)
LABEL = (100, 116, 139)
ACCENT = (30, 58, 138)


def load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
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
# ICAO 9303 check digits (7-3-1 weighting)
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


def build_td3_mrz(issuing_state: str, surname: str, given_names: str, doc_number: str,
                  nationality: str, dob_yymmdd: str, sex: str, expiry_yymmdd: str) -> Tuple[str, str]:
    """A mathematically valid ICAO 9303 TD3 (passport) MRZ."""
    name = surname.upper().replace(" ", "<") + "<<" + given_names.upper().replace(" ", "<")
    line1 = ("P<" + issuing_state + name).ljust(44, "<")[:44]
    doc = doc_number.upper().ljust(9, "<")[:9]
    opt = "<" * 14
    doc_cd = icao_check_digit(doc)
    dob_cd = icao_check_digit(dob_yymmdd)
    exp_cd = icao_check_digit(expiry_yymmdd)
    opt_cd = "<"
    composite = icao_check_digit(doc + doc_cd + dob_yymmdd + dob_cd + expiry_yymmdd + exp_cd + opt + opt_cd)
    line2 = doc + doc_cd + nationality + dob_yymmdd + dob_cd + sex + expiry_yymmdd + exp_cd + opt + opt_cd + composite
    assert len(line1) == 44 and len(line2) == 44
    return line1, line2


def yymmdd(iso: str) -> str:
    y, m, d = iso.split("-")
    return y[2:] + m + d


def human_date(iso: str) -> str:
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    y, m, d = iso.split("-")
    return f"{d} {months[int(m) - 1]} {y}"


# --------------------------------------------------------------------------- #
# Portrait acquisition
# --------------------------------------------------------------------------- #
def fetch_portrait(key: str, local_dir: Optional[str], retries: int = 3) -> Image.Image:
    """Load a portrait from a local folder if given, else download it (with retries)."""
    if local_dir:
        path = os.path.join(local_dir, key + ".jpg")
        if os.path.isfile(path):
            return Image.open(path).convert("RGB")
    url = PORTRAIT_URLS[key]
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/jpeg,image/*"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            if local_dir:
                os.makedirs(local_dir, exist_ok=True)
                img.save(os.path.join(local_dir, key + ".jpg"), quality=95)
            return img
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_error = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Could not download portrait {url}: {last_error}")


def passport_portrait(src: Image.Image, width: int, height: int) -> Image.Image:
    """Crop to the ICAO 35x45 head-and-shoulders ratio and upscale cleanly."""
    w, h = src.size
    target_ratio = width / float(height)
    crop_h = h
    crop_w = int(round(crop_h * target_ratio))
    if crop_w > w:
        crop_w = w
        crop_h = int(round(crop_w / target_ratio))
    x0 = (w - crop_w) // 2
    y0 = 0
    face = src.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((width, height), Image.LANCZOS)
    face = face.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
    face = ImageEnhance.Color(face).enhance(0.88)          # printed-photo look
    face = ImageEnhance.Contrast(face).enhance(1.04)
    return face


def live_selfie(src: Image.Image, seed: int, zoom: float, shift: Tuple[float, float],
                angle: float, brightness: float, warmth: float) -> Image.Image:
    """Simulate a webcam capture of the same person: new framing, light, colour and sensor noise."""
    rng = np.random.default_rng(seed)
    big = src.resize((SELFIE_SIZE, SELFIE_SIZE), Image.LANCZOS)
    big = big.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=big.getpixel((2, 2)))
    crop = SELFIE_SIZE / zoom
    cx = SELFIE_SIZE / 2 + shift[0] * SELFIE_SIZE
    cy = SELFIE_SIZE / 2 + shift[1] * SELFIE_SIZE
    box = (int(cx - crop / 2), int(cy - crop / 2), int(cx + crop / 2), int(cy + crop / 2))
    img = big.crop(box).resize((SELFIE_SIZE, SELFIE_SIZE), Image.LANCZOS)
    img = ImageEnhance.Brightness(img).enhance(brightness)
    arr = np.asarray(img).astype(np.float32)
    arr[..., 0] *= 1.0 + warmth
    arr[..., 2] *= 1.0 - warmth
    arr += rng.normal(0, 2.5, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- #
# Passport data page
# --------------------------------------------------------------------------- #
@dataclass
class PassportSpec:
    surname: str
    given_names: str
    doc_number: str
    sex: str
    dob: str
    expiry: str
    issue: str
    place_of_birth: str
    portrait_key: str


def security_background() -> Image.Image:
    """Very light guilloche watermark on an off-white page."""
    yy, xx = np.mgrid[0:DOC_H, 0:DOC_W].astype(np.float32)
    base = np.empty((DOC_H, DOC_W, 3), dtype=np.float32)
    base[..., 0] = 247
    base[..., 1] = 248
    base[..., 2] = 250
    waves = np.zeros((DOC_H, DOC_W), dtype=np.float32)
    for k in range(7):
        phase = k * 0.9
        curve = 560 + 230 * np.sin(xx / 210.0 + phase) + k * 40
        waves = np.maximum(waves, np.clip(1.4 - np.abs(yy - curve), 0, 1))
    rosette_r = np.sqrt((xx - 1430) ** 2 + (yy - 560) ** 2)
    rings = np.clip(1.3 - np.abs(np.sin(rosette_r / 11.0)) * 9, 0, 1) * (rosette_r < 300)
    pattern = np.maximum(waves, rings * 0.8)
    tint = np.array([206, 218, 236], dtype=np.float32)
    base = base * (1 - pattern[..., None] * 0.35) + tint * (pattern[..., None] * 0.35)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def render_passport(spec: PassportSpec, portrait: Image.Image, mrz: Tuple[str, str]) -> Image.Image:
    page = security_background()
    d = ImageDraw.Draw(page)

    f_title = load_font(FONT_SANS_BOLD, 40)
    f_sub = load_font(FONT_SANS, 24)
    f_label = load_font(FONT_SANS, 21)
    f_value = load_font(FONT_SANS_BOLD, 34)
    f_spec = load_font(FONT_SANS_BOLD, 40)
    f_mrz = load_font(FONT_MONO, 58)

    # Header
    d.rectangle([0, 0, DOC_W, 12], fill=ACCENT)
    d.text((96, 54), "REPUBLIC OF UTOPIA", font=f_title, fill=ACCENT)
    d.text((96, 108), "PASSPORT  ·  PASSEPORT  ·  PASAPORTE", font=f_sub, fill=LABEL)
    spec_w = d.textlength("SPECIMEN", font=f_spec)
    d.rectangle([DOC_W - 96 - spec_w - 28, 52, DOC_W - 96, 110], outline=(185, 28, 28), width=3)
    d.text((DOC_W - 96 - spec_w - 14, 58), "SPECIMEN", font=f_spec, fill=(185, 28, 28))
    d.line([(96, 166), (DOC_W - 96, 166)], fill=(203, 213, 225), width=2)

    # Portrait with thin frame
    x0, y0, x1, y1 = PORTRAIT_BOX
    page.paste(passport_portrait(portrait, x1 - x0, y1 - y0), (x0, y0))
    d.rectangle([x0 - 1, y0 - 1, x1, y1], outline=(148, 163, 184), width=2)

    # Ghost image (secondary portrait security feature)
    ghost = passport_portrait(portrait, 150, 193).convert("L")
    ghost = ImageEnhance.Contrast(ghost).enhance(0.35)
    ghost_rgb = Image.merge("RGB", (ghost, ghost, ghost))
    gx, gy = DOC_W - 96 - 150, 760
    region = page.crop((gx, gy, gx + 150, gy + 193))
    page.paste(Image.blend(region, ghost_rgb, 0.28), (gx, gy))

    def field(x: int, y: int, label: str, value: str) -> None:
        d.text((x, y), label, font=f_label, fill=LABEL)
        d.text((x, y + 28), value, font=f_value, fill=INK)

    c1, c2, c3 = 590, 1000, 1290
    field(c1, 210, "Type / Type", "P")
    field(c2, 210, "Code / Code", "UTO")
    field(c3, 210, "Passport No. / No. du passeport", spec.doc_number)
    field(c1, 310, "Surname / Nom", spec.surname.upper())
    field(c1, 410, "Given names / Prénoms", spec.given_names.upper())
    field(c1, 510, "Nationality / Nationalité", "UTOPIAN")
    field(c1, 610, "Date of birth / Date de naissance", human_date(spec.dob))
    field(c2 + 100, 610, "Sex / Sexe", spec.sex)
    field(c1, 710, "Place of birth / Lieu de naissance", spec.place_of_birth.upper())
    field(c1, 810, "Date of issue / Date de délivrance", human_date(spec.issue))
    field(c2 + 100, 810, "Authority / Autorité", "MIN. OF INTERIOR")
    field(c1, 910, "Date of expiry / Date d'expiration", human_date(spec.expiry))

    d.line([(x0, y1 + 70), (x1, y1 + 70)], fill=(148, 163, 184), width=2)
    d.text((x0, y1 + 80), "Holder's signature / Signature du titulaire", font=f_label, fill=LABEL)

    # Machine readable zone on a clean white band
    d.rectangle([0, MRZ_TOP - 34, DOC_W, DOC_H], fill=(255, 255, 255))
    d.text((MRZ_X, MRZ_TOP), mrz[0], font=f_mrz, fill=(10, 10, 10))
    d.text((MRZ_X, MRZ_TOP + 100), mrz[1], font=f_mrz, fill=(10, 10, 10))
    return page


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_jpeg(img: Image.Image, path: str, quality: int, subsampling: int = 0) -> None:
    img.convert("RGB").save(path, "JPEG", quality=quality, subsampling=subsampling, optimize=True)


def forge_dob(authentic: Image.Image, mrz: Tuple[str, str], new_dob: str) -> Tuple[Image.Image, Tuple[str, str]]:
    """
    Simulate an edit of an issued passport scan:
      * the printed DOB is retyped with a different year,
      * the six DOB digits in MRZ line 2 are overwritten WITHOUT fixing the check digit,
      * a high-contrast entry stamp from another source (different JPEG quality) is spliced in.
    """
    forged = authentic.copy()
    d = ImageDraw.Draw(forged)
    f_value = load_font(FONT_SANS_BOLD, 34)
    f_mrz = load_font(FONT_MONO, 58)

    d.rectangle([586, 636, 960, 680], fill=(247, 248, 250))
    d.text((590, 638), human_date(new_dob), font=f_value, fill=INK)

    line2 = mrz[1][:13] + yymmdd(new_dob) + mrz[1][19:]
    cw = f_mrz.getlength("0")
    mx = MRZ_X + 13 * cw
    d.rectangle([int(mx) - 2, MRZ_TOP + 96, int(mx + 6 * cw) + 2, MRZ_TOP + 176], fill=(255, 255, 255))
    d.text((mx, MRZ_TOP + 100), line2[13:19], font=f_mrz, fill=(10, 10, 10))

    stamp = Image.new("RGB", (400, 220), (255, 255, 255))
    sd = ImageDraw.Draw(stamp)
    f_s = load_font(FONT_SANS_BOLD, 34)
    f_ss = load_font(FONT_SANS_BOLD, 22)
    sd.rectangle([6, 6, 394, 214], outline=(190, 18, 60), width=7)
    sd.text((30, 26), "ENTRY ADMITTED", font=f_s, fill=(190, 18, 60))
    sd.text((30, 88), "PORT 07  ·  GATE 3B", font=f_ss, fill=(30, 58, 138))
    sd.text((30, 130), "12 NOV 2026", font=f_s, fill=(30, 58, 138))
    noise = np.random.default_rng(2024).integers(-40, 40, size=(220, 400, 3), dtype=np.int16)
    stamp = Image.fromarray(np.clip(np.asarray(stamp).astype(np.int16) + noise, 0, 255).astype(np.uint8))
    stamp = jpeg_roundtrip(stamp, 55)
    forged.paste(stamp, (1293, 381))          # deliberately off the 8x8 JPEG grid
    return forged, (mrz[0], line2)


# --------------------------------------------------------------------------- #
# Main routine
# --------------------------------------------------------------------------- #
def generate(out_dir: str, portraits_dir: Optional[str] = None) -> Dict[str, dict]:
    os.makedirs(out_dir, exist_ok=True)
    # Portrait cache lives beside (not inside) the served sample folder
    cache = portraits_dir or os.path.join(os.path.dirname(os.path.abspath(out_dir)), ".portrait_cache")
    P = {k: fetch_portrait(k, cache) for k in PORTRAIT_URLS}

    specs = {
        "01": PassportSpec("MERCER", "ELENA SOFIA", "U31842076", "F", "1990-03-14", "2031-08-15",
                           "2021-08-16", "PORT HAVEN", "women_44"),
        "03": PassportSpec("VOLKOV", "DMITRI ANTON", "P89451203", "M", "1979-11-02", "2030-05-19",
                           "2020-05-20", "EASTGATE", "men_32"),
        "04": PassportSpec("HALVORSEN", "INGRID MAE", "U77103548", "F", "1988-09-30", "2022-05-11",
                           "2012-05-12", "LAKESIDE", "women_68"),
    }

    def mrz_for(s: PassportSpec) -> Tuple[str, str]:
        return build_td3_mrz("UTO", s.surname, s.given_names, s.doc_number, "UTO",
                             yymmdd(s.dob), s.sex, yymmdd(s.expiry))

    manifest: Dict[str, dict] = {}

    m01 = mrz_for(specs["01"])
    page01 = render_passport(specs["01"], P["women_44"], m01)
    save_jpeg(page01, os.path.join(out_dir, "01_valid_passport.jpg"), AUTHENTIC_JPEG_QUALITY)
    manifest["01_valid_passport.jpg"] = {"selfie": "01_matching_selfie.jpg", "expected": "REAL"}

    authentic = jpeg_roundtrip(page01, AUTHENTIC_JPEG_QUALITY)
    forged, m02 = forge_dob(authentic, m01, "1996-03-14")
    save_jpeg(forged, os.path.join(out_dir, "02_tampered_dob_passport.jpg"), AUTHENTIC_JPEG_QUALITY)
    manifest["02_tampered_dob_passport.jpg"] = {"selfie": "01_matching_selfie.jpg", "expected": "FAKE",
                                                "note": "DOB 1990 -> 1996 without fixing the check digit"}

    m03 = mrz_for(specs["03"])
    save_jpeg(render_passport(specs["03"], P["men_32"], m03),
              os.path.join(out_dir, "03_blacklisted_passport.jpg"), AUTHENTIC_JPEG_QUALITY)
    manifest["03_blacklisted_passport.jpg"] = {"selfie": "03_matching_selfie.jpg", "expected": "FAKE"}

    m04 = mrz_for(specs["04"])
    save_jpeg(render_passport(specs["04"], P["women_68"], m04),
              os.path.join(out_dir, "04_expired_passport.jpg"), AUTHENTIC_JPEG_QUALITY)
    manifest["04_expired_passport.jpg"] = {"selfie": "04_matching_selfie.jpg", "expected": "FAKE"}

    selfies = {
        "01_matching_selfie.jpg": ("women_44", 11, 1.10, (0.01, 0.02), 2.0, 1.06, 0.03),
        "03_matching_selfie.jpg": ("men_32", 33, 1.08, (-0.01, 0.01), -1.5, 0.95, 0.02),
        "04_matching_selfie.jpg": ("women_68", 44, 1.12, (0.0, 0.02), 1.5, 1.04, -0.02),
        "05_impersonator_selfie.jpg": ("men_75", 55, 1.10, (0.0, 0.02), -1.0, 1.02, 0.02),
    }
    for name, (key, seed, zoom, shift, angle, bright, warm) in selfies.items():
        save_jpeg(live_selfie(P[key], seed, zoom, shift, angle, bright, warm),
                  os.path.join(out_dir, name), 88, subsampling=2)
    manifest["05_impersonator_selfie.jpg"] = {"document": "01_valid_passport.jpg", "expected": "FAKE"}

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Generate VeriBorder specimen test documents")
    parser.add_argument("--out", default=os.path.join(here, "sample_docs"), help="output folder")
    parser.add_argument("--portraits", default=None,
                        help="folder with local portrait copies (women_44.jpg, men_32.jpg, men_75.jpg, women_68.jpg)")
    args = parser.parse_args()
    generate(args.out, args.portraits)
    print(f"[VeriBorder] Specimen samples written to {args.out}")
    print("  01_valid_passport.jpg        + 01_matching_selfie.jpg     -> REAL")
    print("  02_tampered_dob_passport.jpg + 01_matching_selfie.jpg     -> FAKE (MRZ checksum + ELA)")
    print("  03_blacklisted_passport.jpg  + 03_matching_selfie.jpg     -> FAKE (watchlist)")
    print("  04_expired_passport.jpg      + 04_matching_selfie.jpg     -> FAKE (expired)")
    print("  01_valid_passport.jpg        + 05_impersonator_selfie.jpg -> FAKE (biometric mismatch)")


if __name__ == "__main__":
    main()
