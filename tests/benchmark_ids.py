"""
VeriBorder accuracy benchmark: 500 synthetic IDs
================================================

Builds 500 varied specimen documents (each with a selfie), sends every one through
POST /api/screen and counts how often the verdict is right.

  * 300 "practice" IDs: look at these while improving the engine.
  * 200 "final" IDs: different names, numbers, dates and capture settings. Use them only
    for the final score, otherwise the score says how well the rules were fitted, not how
    well they work.

All people are fictional, all faces are the eight synthetic portraits in ./portraits and
every page is marked SPECIMEN. So this measures the engine on synthetic documents. It says
nothing certain about real passports photographed at a real desk.

Expected verdicts
-----------------
  genuine document, readable image            REAL
  genuine document, unreadably blurred / dark CHECK AGAIN
  forged, expired, listed or borrowed ID      FAKE

Usage
-----
    python tests/benchmark_ids.py --build DIR                    # render the 500 IDs once
    python tests/benchmark_ids.py --run DIR --split practice --out practice.json
    python tests/benchmark_ids.py --run DIR --split final    --out final.json
    python tests/benchmark_ids.py --run DIR --split final --app /path/to/other/version
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERDICT = {"CLEAR": "REAL", "REJECT": "FAKE", "FLAG": "CHECK AGAIN"}

# --------------------------------------------------------------------------- #
# The case list
# --------------------------------------------------------------------------- #
PASSPORTS = ("india", "uk", "eu")
SURNAMES = {
    "practice": "SHAH NAIR KAPOOR IYER BOSE REDDY WALKER HUGHES TURNER PALMER SCHMIDT WEBER FISCHER ROSSI MORETTI "
                "SILVA COSTA DUBOIS LAURENT JANSEN VISSER NYSTROM LINDGREN KOWALSKI NOWAK OKONKWO MENSAH DIALLO "
                "TANAKA SUZUKI NGUYEN ZHOU HASSAN RAHMAN QURESHI ONEILL MACDONALD WOLFESCHLEGEL LI BUXTON".split(),
    "final": "MENON PILLAI CHAUHAN BANERJEE SAXENA GILL COOPER BENNETT FOSTER HAYES KRUGER VOGEL BRANDT GALLO RICCI "
             "PEREIRA ALMEIDA MOREAU FONTAINE DEVRIES BAKKER BERGSTROM HOLM WISNIEWSKI ZIELINSKI ADEYEMI BOATENG "
             "TRAORE KOBAYASHI YAMADA PHAM WANG FAROUK ISLAM SIDDIQUI GALLAGHER MONTGOMERY VANDERBERG WU QUIGLEY".split(),
}
GIVEN = {
    "practice": {"F": "ANITA KAVYA MEERA DIYA ALICE EMMA CLARA SOFIA GIULIA INES AMINA YUKI LINH ZARA OLIVIA JO".split(),
                 "M": "ARJUN ROHAN VIKRAM KABIR OLIVER GEORGE LUKAS MATTEO PEDRO HUGO KWAME KENJI MINH OMAR LIAM BO".split()},
    "final": {"F": "ISHITA POOJA RADHIKA TARA GRACE LUCY HANNA CHIARA BEATRIZ CAMILLE FATOU AIKO THUY LAYLA MAEVE UMA".split(),
              "M": "ADITYA KARAN NIKHIL DEV HENRY SAMUEL JONAS LORENZO TIAGO ANTOINE KOFI HARUTO QUANG YUSUF DECLAN AL".split()},
}
PLACES = "PUNE JAIPUR LEEDS YORK BREMEN KASSEL PORTO TURIN LYON UTRECHT MALMO KRAKOW ACCRA OSAKA HUE CORK".split()
FACES = {"F": "acde", "M": "bfgh"}
WATCHLISTED = ("P89451203", "X00192834", "Z77412098", "M44109283", "K90218374", "C19630417")

# How a genuine page reaches the server
CAPTURES = ("flatbed", "flatbed_nometa", "messenger", "tilted", "uneven_light", "png", "phone", "phone_rotated")

# (kind, expected verdict, document types, count in practice, count in final)
PLAN = [
    ("genuine", "REAL", PASSPORTS, 60, 40),
    ("genuine", "REAL", ("visa",), 20, 14),
    ("genuine", "REAL", ("td1",), 22, 14),
    ("genuine", "REAL", ("dl",), 22, 14),
    ("genuine", "REAL", ("college",), 22, 14),
    ("unreadable", "CHECK AGAIN", PASSPORTS + ("td1", "dl", "college"), 14, 10),
    ("dob_edited", "FAKE", PASSPORTS + ("visa",), 16, 11),            # printed + MRZ, check digit left wrong
    ("dob_edited_print_only", "FAKE", PASSPORTS + ("visa",), 14, 9),  # MRZ left alone
    ("dob_edited_new_digits", "FAKE", PASSPORTS, 10, 6),              # MRZ check digits recomputed
    ("expiry_extended", "FAKE", PASSPORTS, 10, 7),                    # expired page, dates pushed forward
    ("photo_swapped", "FAKE", PASSPORTS + ("td1", "dl", "college"), 20, 14),
    ("stamp_pasted", "FAKE", PASSPORTS, 8, 5),
    ("wrong_person", "FAKE", PASSPORTS + ("visa", "td1", "dl", "college"), 18, 12),
    ("expired", "FAKE", PASSPORTS + ("visa", "td1", "dl"), 12, 8),
    ("watchlisted", "FAKE", PASSPORTS + ("td1",), 10, 7),
    ("editor_metadata", "FAKE", PASSPORTS + ("visa", "td1", "dl", "college"), 8, 5),
    ("second_identity", "FAKE", PASSPORTS, 8, 6),
    ("licence_number_wrong", "FAKE", ("dl",), 6, 4),
]


def case_list() -> List[Dict[str, Any]]:
    cases = []
    for split, column in (("practice", 3), ("final", 4)):
        for p, row in enumerate(PLAN):
            for k in range(row[column]):
                rng = random.Random(f"{split}/{p}/{k}")
                kind, expected, types = row[:3]
                sex = rng.choice("FM")
                face = rng.choice(FACES[sex])
                capture = CAPTURES[k % len(CAPTURES)] if kind == "genuine" else rng.choice(CAPTURES)
                style = types[(k // len(CAPTURES) + k) % len(types)]
                case = {
                    "id": f"{split[0]}{p:02d}-{k:02d}", "split": split, "kind": kind, "expected": expected,
                    "style": style, "capture": capture, "sex": sex, "face": face,
                    "other_face": rng.choice([f for f in "abcdefgh" if f != face]),
                    "surname": rng.choice(SURNAMES[split]),
                    "given": " ".join(rng.sample(GIVEN[split][sex], rng.choice((1, 2, 2)))),
                    "dob": f"{rng.randint(1948, 2006)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    "expiry": f"{rng.randint(2028, 2036)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    "place": rng.choice(PLACES), "seed": rng.randint(1, 10 ** 6),
                    "number": rng.choice((f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.randint(10 ** 7, 10 ** 8 - 1)}",
                                          str(rng.randint(10 ** 8, 10 ** 9 - 1)),
                                          "".join(rng.choice("0123456789CFGHJKLMNPRTVWXYZ") for _ in range(9)))),
                    "doc_mode": "general" if style == "college" or (style == "dl" and rng.random() < 0.5) else "passport",
                    # forgers usually lose the metadata: a messenger or a screenshot strips it
                    "editor_tag": kind == "editor_metadata" or (kind in ("dob_edited", "photo_swapped", "stamp_pasted")
                                                                and rng.random() < 0.25),
                }
                if kind == "expired":
                    case["expiry"] = f"{rng.randint(2015, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                if kind == "expiry_extended":
                    case["true_expiry"] = f"{rng.randint(2018, 2025)}{case['expiry'][4:]}"
                if kind == "watchlisted":
                    case["number"] = rng.choice(WATCHLISTED)
                cases.append(case)
    return cases


# --------------------------------------------------------------------------- #
# Rendering one case
# --------------------------------------------------------------------------- #
def _college_card(case):
    from PIL import Image, ImageDraw
    import generate_samples as gs

    rng = random.Random(case["seed"])
    W, H = 1500, 946
    head = rng.choice(((15, 42, 92), (110, 26, 54), (24, 90, 70), (60, 60, 70)))
    card = Image.new("RGB", (W, H), (248, 249, 252))
    d = ImageDraw.Draw(card)
    d.rectangle((0, 0, W, 170), fill=head)
    d.text((50, 32), f"{case['place']} UNIVERSITY OF UTOPIA", font=gs.font("bold", 52), fill="white")
    d.text((50, 108), "STUDENT IDENTITY CARD", font=gs.font("sans", 36), fill="white")
    card.paste(gs.id_photo(gs.load_portrait(case["face"]), 370, 474), (60, 236))
    y, m, dd = case["dob"].split("-")
    ey, em, ed = case["expiry"].split("-")
    number_label = rng.choice(("USN:", "ID No:", "Roll No:"))
    case["number"] = f"1UT{rng.randint(20, 26)}{rng.choice(('CS', 'EC', 'ME', 'IS'))}{rng.randint(1, 199):03d}"
    for i, (lab, val) in enumerate((("Name:", f"{case['given']} {case['surname']}"), (number_label, case["number"]),
                                    (rng.choice(("DOB:", "Date of Birth:")), f"{dd}/{m}/{y}"),
                                    (rng.choice(("Valid Thru:", "Valid Till:")), f"{ed}/{em}/{ey}"))):
        d.text((490, 250 + i * 122), lab, font=gs.font("sans", 36), fill=(70, 80, 100))
        d.text((490, 292 + i * 122), val, font=gs.font("bold", 48), fill=(20, 24, 36))
    d.rectangle((0, H - 100, W, H), fill=head)
    d.text((50, H - 80), "SPECIMEN - NOT A REAL DOCUMENT", font=gs.font("bold", 42), fill=(255, 210, 90))
    return card


def _retype(scan, box, draw_fn, seed, pad=12):
    """Paint paper over a printed value and type a new one, as generate_samples.forge_dob does."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    import generate_samples as gs

    rng = np.random.default_rng(seed)
    x, y, w, h = box
    patch = scan.crop((x - pad, y - 10, x + w + pad, y + h + 10))
    arr = np.asarray(patch).astype(np.float32)
    fill = np.median(np.concatenate([arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3)]), axis=0)
    p = Image.fromarray(np.clip(fill + rng.normal(0, 5.0, arr.shape), 0, 255).astype(np.uint8))
    draw_fn(ImageDraw.Draw(p))
    p = gs.jpeg_cycle(p.filter(ImageFilter.GaussianBlur(0.5)), 96)
    out = scan.copy()
    out.paste(p, (x - pad + (3 if pad > 3 else 0), y - 7))
    return out


def _forge_field(scan, doc, field, new_value, seed, in_mrz, fix_digits):
    """Retype the birth or expiry date in print and, optionally, in the MRZ."""
    import generate_samples as gs

    x, y, w, h = doc.layout[field]
    out = _retype(scan, (x, y, w + 30, h),
                  lambda d: d.text((16, 12), gs.human_date(new_value), font=gs.font("bold", 33), fill=gs.INK), seed)
    if not in_mrz:
        return out
    l2 = doc.mrz()[1]
    start = 13 if field == "dob" else 21
    new = l2[:start] + gs.yymmdd(new_value) + l2[start + 6:]
    end = start + 6
    if fix_digits:
        new = new[:end] + gs.icao_check_digit(new[start:end]) + new[end + 1:]
        new = new[:43] + gs.icao_check_digit(new[:10] + new[13:20] + new[21:43])
        end += 1
    fm = gs.font("mono", 58)
    cw = fm.getlength("0")

    def type_over(img, a, b, s):
        return _retype(img, (int(gs.MRZ_X + a * cw), gs.MRZ_TOP + 98, int((b - a) * cw), 70),
                       lambda d: d.text((2, 9), new[a:b], font=fm, fill=(18, 18, 22)), s, pad=1)

    out = type_over(out, start, end, seed + 1)
    return type_over(out, 43, 44, seed + 2) if fix_digits else out


def _on_desk(page, seed, rotated):
    """The page on a desk, photographed by hand with a phone (perspective, light fall-off, noise)."""
    import cv2
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    portrait = page.height > page.width
    PW, PH = (2448, 3264) if portrait else (3264, 2448)
    yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
    desk = np.array(((92, 112, 138), (70, 74, 80), (60, 84, 60), (120, 100, 84))[rng.integers(4)], np.float32)
    img = np.repeat((10 * np.sin(yy / 37 + np.sin(xx / 300)))[..., None], 3, 2) + desk
    share = rng.uniform(0.70, 0.86)
    s = min(PW * share / page.width, PH * share / page.height)
    w, h = page.width * s, page.height * s
    x0, y0 = (PW - w) / 2, (PH - h) / 2
    a = np.radians(rng.uniform(-5, 5))
    quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - np.float32([w / 2, h / 2])
    quad = quad @ np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + np.float32([x0 + w / 2, y0 + h / 2])
    quad += rng.uniform(-0.022, 0.022, (4, 2)).astype(np.float32) * w
    src = cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR).astype(np.float32)
    H, W = src.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), quad.astype(np.float32))
    mask = cv2.warpPerspective(np.ones((H, W), np.float32), M, (PW, PH))[..., None]
    img = img * (1 - mask) + cv2.warpPerspective(src, M, (PW, PH)) * mask
    lx, ly = rng.uniform(0.2, 0.8, 2)
    img *= (rng.uniform(0.86, 1.04) - 0.22 * ((xx / PW - lx) ** 2 + (yy / PH - ly) ** 2))[..., None]
    img += rng.normal(0, rng.uniform(1.5, 4.0), img.shape).astype(np.float32)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), rng.uniform(0.5, 1.0))
    out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ex = Image.Exif()
    ex[0x010F], ex[0x0110], ex[0x0131] = "Specimen Phone", "SP-12", "SP12.OS 4.1"
    ex[0x0132] = "2026:12:15 10:00:00"
    if rotated:                                       # phone held sideways: pixels turned, EXIF says so
        out = out.transpose(Image.Transpose.ROTATE_90)
        ex[0x0112] = 6
    return out, ex.tobytes()


def _capture(page, case) -> Tuple[bytes, str]:
    """Turn the finished page into the uploaded file."""
    import numpy as np
    from PIL import Image, ImageFilter
    import generate_samples as gs

    rng = random.Random(case["seed"] + 5)
    how, exif, quality, fmt = case["capture"], b"", rng.randint(80, 94), "JPEG"
    if how in ("flatbed", "tilted", "uneven_light"):
        exif = gs.scan_exif(rng.randint(0, 59))
    if how == "messenger":
        side = rng.choice((1280, 1600))
        page = page.copy()
        page.thumbnail((side, side), Image.LANCZOS)
        quality = rng.randint(72, 84)
    elif how == "tilted":
        page = page.rotate(rng.uniform(-3.5, 3.5), Image.BICUBIC, expand=True, fillcolor=(243, 243, 240))
    elif how == "uneven_light":
        yy, xx = np.mgrid[0:page.height, 0:page.width].astype(np.float32)
        shade = 0.72 + 0.36 * (xx / page.width if rng.random() < 0.5 else yy / page.height)
        spot = np.exp(-(((xx / page.width - rng.uniform(0.4, 0.9)) / 0.10) ** 2
                        + ((yy / page.height - rng.uniform(0.2, 0.6)) / 0.10) ** 2))
        page = Image.fromarray(np.clip(np.asarray(page) * shade[..., None] + 70 * spot[..., None], 0, 255).astype(np.uint8))
    elif how == "png":
        fmt = "PNG"
    elif how.startswith("phone"):
        page, exif = _on_desk(page, case["seed"] + 6, how == "phone_rotated")
        quality = rng.randint(88, 94)
    if case["kind"] == "unreadable":
        scale = max(page.size) / 1800
        if rng.random() < 0.7:
            page = page.filter(ImageFilter.GaussianBlur(rng.uniform(7, 10) * scale))
        else:
            page = page.point(lambda v: int(v * 0.12))
    if case["editor_tag"]:
        fmt = "JPEG"
        exif = gs.scan_exif(3, rng.choice(("Adobe Photoshop 25.3 (Windows)", "GIMP 2.10.36", "Canva")), "2026:12:20 21:10:00")
    buf = io.BytesIO()
    if fmt == "PNG":
        page.save(buf, "PNG", compress_level=1)
    else:
        page.save(buf, "JPEG", quality=quality, subsampling=2, exif=exif)
    return buf.getvalue(), fmt.lower()


def _page(case):
    """Clean page -> flatbed scan -> forgery (made on the first-generation scan)."""
    import generate_samples as gs

    kind, seed = case["kind"], case["seed"]
    year = int(case["expiry"][:4])
    issue = f"{year - 10}{case['expiry'][4:]}"
    doc = gs.Doc(case["style"] if case["style"] in gs.THEMES else "eu", case["surname"], case["given"], case["number"],
                 case["sex"], case["dob"], case.get("true_expiry", case["expiry"]), issue, case["place"], "UTO OFFICE",
                 case["face"], seed=seed)
    if case["style"] == "visa":
        doc.issue, doc.visa_from, doc.passport_ref = "2026-10-20", "2026-11-01", "K4821739"
        if kind == "expired":
            doc.issue = doc.visa_from = f"{year - 1}{case['expiry'][4:]}"
    if case["style"] == "td1":
        clean, box = gs.render_id_card(doc), (210, 300, 330, 424)
    elif case["style"] == "dl":
        encoded = case["dob"]
        if kind == "licence_number_wrong":
            encoded = f"{int(encoded[:4]) - 7}{encoded[4:]}"
        doc.number = case["number"] = gs.licence_number(doc.surname, doc.given, encoded, doc.sex)
        clean, box = gs.render_driving_licence(doc), (80, 210, 330, 424)
    elif case["style"] == "college":
        clean, box = _college_card(case), (60, 236, 370, 474)
    else:
        clean = gs.render(doc)
        box = doc.layout["portrait"]
    page = gs.scanner(clean, seed + 1)
    if kind in ("dob_edited", "dob_edited_print_only", "dob_edited_new_digits", "expiry_extended",
                "photo_swapped", "stamp_pasted", "editor_metadata"):
        page = gs.jpeg_cycle(page, gs.SCAN_QUALITY)
    if kind.startswith("dob_edited"):
        new = f"{int(case['dob'][:4]) - random.Random(seed).choice((3, 5, 8))}{case['dob'][4:]}"
        page = _forge_field(page, doc, "dob", new, seed + 2, kind != "dob_edited_print_only", kind.endswith("new_digits"))
    elif kind == "expiry_extended":
        page = _forge_field(page, doc, "expiry", case["expiry"], seed + 2, True, False)
    elif kind == "photo_swapped":
        page = gs.swap_card_photo(page, box, gs.load_portrait(case["other_face"]), seed + 2)
    elif kind == "stamp_pasted":
        page = gs.forge_stamp(page, seed + 2)
    elif kind == "editor_metadata":
        page = gs.metadata_edit(page)
    return page


def _selfie(case) -> bytes:
    import generate_samples as gs

    rng = random.Random(case["seed"] + 9)
    face = case["other_face"] if case["kind"] in ("photo_swapped", "wrong_person") else case["face"]
    img = gs.live_selfie(gs.load_portrait(face), case["seed"], rng.uniform(1.0, 1.18),
                         (rng.uniform(-0.04, 0.04), rng.uniform(-0.03, 0.04)), rng.uniform(-9, 9),
                         rng.uniform(0.68, 1.18), rng.uniform(-0.05, 0.07))
    if rng.random() < 0.4:
        img = img.resize((480, 480))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(70, 92), subsampling=2)
    return buf.getvalue()


def _build_one(args) -> Dict[str, Any]:
    folder, case = args
    data, ext = _capture(_page(case), case)
    case["document"], case["selfie"] = f"{case['id']}.{ext}", f"{case['id']}_selfie.jpg"
    with open(os.path.join(folder, case["document"]), "wb") as fh:
        fh.write(data)
    with open(os.path.join(folder, case["selfie"]), "wb") as fh:
        fh.write(_selfie(case))
    if case["kind"] == "second_identity":             # same person, seen first under another name
        first = dict(case, kind="genuine", capture="flatbed", surname="ORIGINAL", number="U5510" + case["number"][-4:],
                     dob="1980-01-01", seed=case["seed"] + 77)
        data, ext = _capture(_page(first), first)
        case["seen_before"] = f"{case['id']}_first.{ext}"
        with open(os.path.join(folder, case["seen_before"]), "wb") as fh:
            fh.write(data)
    return case


# --------------------------------------------------------------------------- #
# Screening
# --------------------------------------------------------------------------- #
_CLIENT = None


def _start_app(app_root: str) -> None:
    global _CLIENT
    os.environ["OMP_THREAD_LIMIT"] = "1"
    tmp = tempfile.mkdtemp(prefix="veriborder-bench-")
    os.environ["VERIBORDER_DB"] = os.path.join(tmp, "bench.db")
    os.environ["VERIBORDER_UPLOADS"] = os.path.join(tmp, "uploads")
    sys.path.insert(0, app_root)
    from fastapi.testclient import TestClient
    import app

    _CLIENT = TestClient(app.app)
    _CLIENT.__enter__()


def _run_one(args) -> Dict[str, Any]:
    folder, case = args
    import database

    def send(doc_file: str) -> Dict[str, Any]:
        with open(os.path.join(folder, doc_file), "rb") as a, open(os.path.join(folder, case["selfie"]), "rb") as b:
            r = _CLIENT.post("/api/screen", files={"document_image": (doc_file, a.read()), "live_selfie": ("s.jpg", b.read())},
                             data={"doc_mode": case["doc_mode"], "privacy_mode": "false"})
        r.raise_for_status()
        return r.json()

    # Every case starts with an empty history: eight faces are reused across 500 made-up holders
    database.clear_scan_history()
    database._VOLATILE.clear()
    if case.get("seen_before"):
        send(case["seen_before"])
    t = time.perf_counter()
    j = send(case["document"])
    layers, doc = j.get("layers") or {}, j.get("document") or {}
    return {**case, "got": VERDICT[j["verdict_code"]], "score": j.get("trust_score"),
            "flags": [f["code"] for f in j.get("flags", [])], "seconds": round(time.perf_counter() - t, 2),
            "read": {k: doc.get(k) for k in ("doc_number", "surname", "given_names", "dob", "expiry_date")},
            "ela": {k: (layers.get("ela") or {}).get(k) for k in ("anomaly_percent", "largest_flagged_cluster_blocks",
                                                                  "suspicious_regions", "downscaled")},
            "mrz": {k: (layers.get("mrz") or {}).get(k) for k in ("mrz_type", "mrz_lines", "parser", "checksum_valid")},
            "align": (layers.get("alignment") or {}).get("reason"), "quality": layers.get("quality"),
            "portrait": layers.get("portrait"), "similarity": (layers.get("biometric") or {}).get("similarity")}


def summary(rows: List[Dict[str, Any]]) -> str:
    right = sum(r["got"] == r["expected"] for r in rows)
    lines = [f"{right} of {len(rows)} verdicts right ({100 * right / len(rows):.1f}%)"]
    fakes = [r for r in rows if r["expected"] == "FAKE"]
    real = [r for r in rows if r["expected"] == "REAL"]
    lines.append(f"  fakes passed as REAL: {sum(r['got'] == 'REAL' for r in fakes)} of {len(fakes)}"
                 f"   |   genuine called FAKE: {sum(r['got'] == 'FAKE' for r in real)} of {len(real)}")
    for title, key in (("kind", lambda r: r["kind"]), ("genuine, by document", lambda r: r["style"]),
                       ("genuine, by capture", lambda r: r["capture"])):
        groups: Dict[str, Counter] = defaultdict(Counter)
        for r in rows if title == "kind" else real:
            groups[key(r)][r["got"]] += 1
            groups[key(r)]["right"] += r["got"] == r["expected"]
        lines.append(f"\n  {title:<26}right/total   REAL  CHECK  FAKE")
        for name, c in groups.items():
            total = c["REAL"] + c["CHECK AGAIN"] + c["FAKE"]
            lines.append(f"  {name:<26}{c['right']:>4}/{total:<8}{c['REAL']:>5}{c['CHECK AGAIN']:>7}{c['FAKE']:>6}")
    secs = sorted(r["seconds"] for r in rows)
    lines.append(f"\n  time per scan: median {secs[len(secs) // 2]:.2f} s, slowest {secs[-1]:.2f} s")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", metavar="DIR", help="render the IDs into DIR")
    ap.add_argument("--run", metavar="DIR", help="screen the IDs in DIR")
    ap.add_argument("--split", choices=("practice", "final"), default="practice")
    ap.add_argument("--app", default=ROOT, help="folder of the VeriBorder version to test")
    ap.add_argument("--out", help="write every result to this JSON file")
    ap.add_argument("--only", help="comma-separated kinds or case ids")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    ctx = get_context("spawn")
    if args.build:
        os.makedirs(args.build, exist_ok=True)
        sys.path.insert(0, ROOT)
        with ctx.Pool(args.workers) as pool:
            cases = pool.map(_build_one, [(args.build, c) for c in case_list()], chunksize=4)
        with open(os.path.join(args.build, "cases.json"), "w", encoding="utf-8") as fh:
            json.dump(cases, fh, indent=1)
        print(f"{len(cases)} IDs written to {args.build}: "
              f"{sum(c['split'] == 'practice' for c in cases)} practice, {sum(c['split'] == 'final' for c in cases)} final")
    if args.run:
        with open(os.path.join(args.run, "cases.json"), encoding="utf-8") as fh:
            cases = [c for c in json.load(fh) if c["split"] == args.split]
        if args.only:
            wanted = set(args.only.split(","))
            cases = [c for c in cases if c["kind"] in wanted or c["id"] in wanted]
        with ctx.Pool(args.workers, _start_app, (os.path.abspath(args.app),)) as pool:
            rows = pool.map(_run_one, [(args.run, c) for c in cases], chunksize=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(rows, fh, indent=1)
        print(summary(rows))


if __name__ == "__main__":
    main()
