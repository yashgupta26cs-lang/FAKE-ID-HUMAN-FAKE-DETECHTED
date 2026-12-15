"""
Synthetic General Photo ID (no MRZ) for the automated tests: a college-style ID card
photographed with a phone on a desk (perspective, sensor noise, phone JPEG + EXIF),
plus a webcam selfie of the same synthetic person. Everything is marked SPECIMEN and
uses the synthetic StyleGAN portrait person_e (never a real person).
"""
from __future__ import annotations

import io
import os
import sys
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import generate_samples as gs  # noqa: E402

CARD = {"name": "ANIKA R MEHTA", "id": "1UT24CS042", "dob": "14/08/2005", "valid": "31/07/2029"}


def render_card() -> Image.Image:
    W, H = 1012, 638                                   # CR80 card at ~300 dpi
    card = Image.new("RGB", (W, H), (248, 249, 252))
    d = ImageDraw.Draw(card)
    d.rectangle((0, 0, W, 118), fill=(15, 42, 92))
    d.text((34, 22), "UNIVERSITY OF UTOPIA", font=gs.font("bold", 40), fill=(255, 255, 255))
    d.text((34, 72), "STUDENT IDENTITY CARD", font=gs.font("sans", 26), fill=(200, 214, 240))
    photo = gs.id_photo(gs.load_portrait("e"), 250, 320)
    card.paste(photo, (40, 160))
    d.rectangle((40, 160, 290, 480), outline=(15, 42, 92), width=3)
    f_lab, f_val = gs.font("sans", 26), gs.font("bold", 34)
    rows = [("Name:", CARD["name"]), ("USN:", CARD["id"]), ("DOB:", CARD["dob"]),
            ("Valid Thru:", CARD["valid"])]
    y = 170
    for lab, val in rows:
        d.text((330, y), lab, font=f_lab, fill=(70, 80, 100))
        d.text((330, y + 30), val, font=f_val, fill=(20, 24, 36))
        y += 82
    d.rectangle((0, H - 70, W, H), fill=(15, 42, 92))
    d.text((34, H - 56), "SPECIMEN - NOT A REAL DOCUMENT", font=gs.font("bold", 30), fill=(255, 210, 90))
    return card


def phone_photo(card: Image.Image, seed: int = 7) -> bytes:
    """The card lying on a desk, shot at a slight angle with a 12 MP phone."""
    rng = np.random.default_rng(seed)
    PW, PH = 4000, 3000
    yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
    desk = np.zeros((PH, PW, 3), np.float32)
    desk[..., 0], desk[..., 1], desk[..., 2] = 92, 112, 138             # BGR wood-ish desk
    desk += (12 * np.sin(yy / 37.0 + np.sin(xx / 300.0)))[..., None]
    c = cv2.cvtColor(np.asarray(card.resize((2400, int(2400 * card.size[1] / card.size[0])), Image.LANCZOS)),
                     cv2.COLOR_RGB2BGR).astype(np.float32)
    ch, cw = c.shape[:2]
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    dst = np.float32([[820, 640], [3260, 720], [3180, 2290], [760, 2200]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(c, M, (PW, PH))
    mask = cv2.warpPerspective(np.ones((ch, cw), np.float32), M, (PW, PH))[..., None]
    img = desk * (1 - mask) + warped * mask
    img *= (1.0 - 0.12 * (((xx / PW - 0.5) ** 2 + (yy / PH - 0.5) ** 2) * 2))[..., None]   # lens vignette
    img += rng.normal(0, 2.5, img.shape).astype(np.float32)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ex = Image.Exif()
    ex[0x010F], ex[0x0110] = "Specimen Phone", "SP-12"
    ex[0x0131] = "SP12.OS 4.1"
    ex[0x0132] = "2026:12:15 10:00:00"
    ex[0x8769] = {0x9003: "2026:12:15 10:00:00"}
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=92, subsampling=2, exif=ex.tobytes())
    return buf.getvalue()


def selfie() -> bytes:
    img = gs.live_selfie(gs.load_portrait("e"), 77, 1.08, (0.0, 0.02), 1.0, 1.02, 0.02)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88, subsampling=2)
    return buf.getvalue()


def build() -> Tuple[bytes, bytes]:
    return phone_photo(render_card()), selfie()


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    doc, sf = build()
    open(os.path.join(out, "general_id_phone_photo.jpg"), "wb").write(doc)
    open(os.path.join(out, "general_id_selfie.jpg"), "wb").write(sf)
    print("written to", out)
