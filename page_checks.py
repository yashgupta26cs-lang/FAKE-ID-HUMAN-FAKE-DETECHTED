"""
Cross-checks between different parts of the same page
=====================================================

A forger has to change every copy of a fact. These checks compare the copies:

  check_printed_dates   the birth and expiry dates printed on the page against the MRZ
  check_ghost_portrait  the main photo against the small faded copy printed elsewhere on the page
  check_photo_noise     the grain of the photo against the grain of the paper around it: one scan
                        or one camera shot has one level of noise, a pasted photo brings its own
  find_pasted_patch     the same idea for the rest of the page, e.g. a stamp pasted from another picture
"""
from __future__ import annotations

import re
import threading
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

# Ghost portrait: cosine similarity of the two faces, both reduced to ghost quality.
# Practice set: genuine pages 0.31 and up, swapped photos mostly below 0.17.
GHOST_MISMATCH = 0.20
GHOST_DOUBT = 0.29
# Grain of the photo divided by grain of the paper. Practice set: genuine up to 1.8 (messenger
# copies), usually below 1.2. Only a gross difference counts as proof: a coarse print raster can add grain.
NOISE_DOUBT = 1.85
NOISE_MISMATCH = 3.0
WIPED_SHARE = 0.20                  # strong compression (messenger copies) wipes the grain from part of the page;
                                    # above this share of grainless blocks the comparison means nothing

_LOCK = threading.Lock()          # the face detector keeps its input size and threshold as state
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_DATE = re.compile(r"(?<!\d)(\d{2})\s*([A-Z0-9]{3})\s*(\d{4})(?!\d)")
_LABELS = {"dob": re.compile(r"IRTH|NAISSANCE"), "expiry_date": re.compile(r"EXPI|UNTIL")}
_TITLES = {"dob": "birth date", "expiry_date": "expiry date"}


# --------------------------------------------------------------------------- #
# Printed dates against the MRZ
# --------------------------------------------------------------------------- #
def _parse_date(text: str) -> Optional[date]:
    m = _DATE.search(text.upper())
    if not m:
        return None
    month = m.group(2).replace("0", "O").replace("1", "I").replace("5", "S").replace("6", "G").replace("8", "B")
    if month not in _MONTHS:
        return None
    try:
        return date(int(m.group(3)), _MONTHS.index(month) + 1, int(m.group(1)))
    except ValueError:
        return None


def _flatten(gray: np.ndarray) -> np.ndarray:
    """Even out shadows and glare so print is dark on a uniform light page."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    background = cv2.GaussianBlur(cv2.dilate(small, np.ones((9, 9), np.uint8)), (0, 0), 6)
    background = cv2.resize(background, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, background, scale=250)


def _rows(gray: np.ndarray) -> List[Dict[str, Any]]:
    """Printed words grouped into short runs that share a line."""
    data = pytesseract.image_to_data(gray, config="--oem 1 --psm 11", output_type=pytesseract.Output.DICT)
    runs: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for i, t in enumerate(data["text"]):
        if not t.strip():
            continue
        x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
        run = runs.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]),
                              {"text": "", "x0": x, "y0": y, "x1": x + w, "y1": y + h})
        run["text"] = (run["text"] + " " + t.strip().upper()).strip()
        run.update(x0=min(run["x0"], x), y0=min(run["y0"], y), x1=max(run["x1"], x + w), y1=max(run["y1"], y + h))
    return list(runs.values())


def _read_again(gray: np.ndarray, box: Dict[str, Any]) -> List[Optional[date]]:
    """Two more, enlarged reads of one printed date."""
    pad = 8
    crop = gray[max(0, box["y0"] - pad):box["y1"] + pad, max(0, box["x0"] - pad):box["x1"] + pad]
    s = 56 / crop.shape[0]
    big = cv2.copyMakeBorder(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC),
                             14, 14, 20, 20, cv2.BORDER_CONSTANT, value=250)
    _, black = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return [_parse_date(pytesseract.image_to_string(img, config="--oem 1 --psm 7")) for img in (big, black)]


def check_printed_dates(page: np.ndarray, mrz: Dict[str, Any]) -> Dict[str, Any]:
    """Compare the printed birth and expiry dates with the MRZ. A difference only counts when three
    separate reads of the printed date give the same value, so a smudge is never called a forgery."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    if mrz.get("mrz_type") != "TD1":
        gray = gray[:int(gray.shape[0] * 0.80)]
    s = 1400 / gray.shape[1]
    if s > 1.02 or s < 0.95:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    gray = _flatten(gray)
    rows = _rows(gray)
    dates = [(r, d) for r in rows if (d := _parse_date(r["text"]))]
    out: Dict[str, Any] = {"checked": [], "mismatches": []}
    for field, label in _LABELS.items():
        if not mrz.get(field):
            continue
        expected = date.fromisoformat(mrz[field])
        if any(d == expected for _, d in dates):
            out["checked"].append(field)
            continue
        for r, d in dates:
            height = r["y1"] - r["y0"]
            labelled = any(label.search(q["text"]) and -height < r["y0"] - q["y1"] < 1.5 * height
                           and abs(q["x0"] - r["x0"]) < 3 * height for q in rows)
            if labelled:
                again = _read_again(gray, r)
                if again == [d, d]:
                    out["checked"].append(field)
                    out["mismatches"].append({"field": field, "title": _TITLES[field], "printed": d.isoformat(),
                                              "mrz": mrz[field]})
                elif expected in again:
                    out["checked"].append(field)
                break
    return out


# --------------------------------------------------------------------------- #
# The photo against the rest of the page
# --------------------------------------------------------------------------- #
def _around(gray: np.ndarray, box, margin: float = 0.55) -> np.ndarray:
    x, y, w, h = (float(v) for v in box[:4])
    return gray[max(0, int(y - margin * h)):int(y + h * (1 + margin)), max(0, int(x - margin * w)):int(x + w * (1 + margin))]


def _stretch(face: np.ndarray, blur: float) -> np.ndarray:
    size = (224, max(1, int(224 * face.shape[0] / face.shape[1])))
    img = cv2.GaussianBlur(cv2.resize(face, size, interpolation=cv2.INTER_CUBIC), (0, 0), blur).astype(np.float32)
    lo, hi = np.percentile(img, (2, 98))
    return np.clip((img - lo) / (hi - lo + 1e-3) * 220 + 15, 0, 255).astype(np.uint8)


def check_ghost_portrait(page: np.ndarray, face_box, detector, recognizer) -> Dict[str, Any]:
    """Find a second, smaller portrait on the page and compare it with the main one.
    ``detector`` must not be shared with other code: its settings are changed here."""
    with _LOCK:
        return _compare_ghost(page, face_box, detector, recognizer)


def _compare_ghost(page: np.ndarray, face_box, detector, recognizer) -> Dict[str, Any]:
    full = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    # Search on a 1000 px copy: the detector needs about 250 MB for a 2000 px page, and the server has 512
    s = min(1.0, 1000.0 / max(full.shape))
    gray = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else full
    x, y, w, h = (int(v * s) for v in face_box)
    rest = gray.copy()                                      # hide the main photo, then look for another face
    rest[max(0, y - h // 2):y + int(1.6 * h), max(0, x - w // 2):x + int(1.5 * w)] = int(np.median(gray))

    def faces(img: np.ndarray, threshold: float) -> List[np.ndarray]:
        detector.setInputSize((img.shape[1], img.shape[0]))
        detector.setScoreThreshold(threshold)
        _, found = detector.detect(img)
        return [] if found is None else list(found)

    ghosts: List[np.ndarray] = []
    for clip, blur in ((6, 0.8), (12, 1.4)):                # lift the faded print, more strongly if needed
        lifted = cv2.createCLAHE(clip, (12, 12)).apply(cv2.GaussianBlur(rest, (0, 0), blur))
        ghosts = [f for f in faces(cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR), 0.7) if 0.2 < f[2] / max(w, 1) < 0.6]
        if ghosts:
            break
    if not ghosts:
        return {"found": False}
    ghost = _around(full, max(ghosts, key=lambda f: f[14])[:4] / s)      # compare at full detail
    main = _around(full, face_box)
    main = cv2.resize(main, (ghost.shape[1], ghost.shape[0]), interpolation=cv2.INTER_AREA)   # same loss of detail

    def embed(img: np.ndarray) -> Optional[np.ndarray]:
        colour = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        found = faces(colour, 0.5)
        if not found:
            return None
        e = recognizer.feature(recognizer.alignCrop(colour, max(found, key=lambda f: f[2] * f[3]))).ravel()
        return e / max(float(np.linalg.norm(e)), 1e-9)

    scores = []
    for blur in (1.6, 2.4):
        a, b = embed(_stretch(ghost, blur)), embed(_stretch(main, blur))
        if a is not None and b is not None:
            scores.append(float(a @ b))
    if not scores:
        return {"found": False}
    similarity = float(np.mean(scores))
    status = "MISMATCH" if similarity < GHOST_MISMATCH else "DOUBT" if similarity < GHOST_DOUBT else "MATCH"
    return {"found": True, "similarity": round(similarity, 3), "status": status}


def _grain(gray: np.ndarray, b: int, share: float) -> np.ndarray:
    """Noise level of every b x b block: mean fine detail of its calmest pixels, so that print and
    edges, which fall in the rest of the block, do not count as noise."""
    fine = np.abs(cv2.filter2D(gray, -1, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))) / 6.0
    H, W = gray.shape[0] // b, gray.shape[1] // b
    blocks = np.sort(fine[:H * b, :W * b].reshape(H, b, W, b).transpose(0, 2, 1, 3).reshape(H, W, -1), axis=2)
    return blocks[:, :, :int(b * b * share)].mean(axis=2)


def _wiped(gray: np.ndarray) -> bool:
    return float((_grain(gray, 16, 0.4) < 0.08).mean()) > WIPED_SHARE


def find_pasted_patch(page: np.ndarray, face_box) -> Dict[str, Any]:
    """Largest compact area, outside the photo, with much more grain than the paper around it.
    Finds patches of about 1% of the page or more; a retyped date is too small to show up."""
    b = 16
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if _wiped(gray):
        return {"checked": False}
    grain = _grain(gray, b, 0.4)
    H, W = grain.shape
    size = 31 if min(H, W) > 31 else 21
    if min(H, W) < size:
        return {"checked": False}
    usual = cv2.medianBlur((grain * 60).clip(0, 255).astype(np.uint8), size).astype(np.float32) / 60
    ratio = (grain + 0.12) / (usual + 0.12)
    x, y, w, h = face_box
    ratio[max(0, int((y - 0.6 * h) / b)):int((y + 1.6 * h) / b) + 1,
          max(0, int((x - 0.6 * w) / b)):int((x + 1.6 * w) / b) + 1] = 1.0
    mask = cv2.morphologyEx((ratio > 2.5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return {"checked": True, "status": "NONE"}
    k = 1 + int(np.argmax(stats[1:, 4]))
    bx, by, bw, bh, area = (int(v) for v in stats[k])
    fill, share = area / float(bw * bh), area / float(H * W)
    level = float(np.median(ratio[labels == k]))
    found = share >= 0.012 and fill >= 0.55 and min(bw, bh) >= 5
    return {"checked": True, "status": ("MISMATCH" if level >= NOISE_MISMATCH else "DOUBT") if found else "NONE",
            "ratio": round(level, 2), "page_share": round(share, 4), "fill": round(fill, 2),
            "box": [bx * b, by * b, bw * b, bh * b]}


def check_photo_noise(page: np.ndarray, face_box) -> Dict[str, Any]:
    """Grain of the photo against grain of the page. ``page`` must be the picture as uploaded:
    straightening a page smooths the grain away."""
    x, y, w, h = (max(0, int(v)) for v in face_box)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = 16
    H, W = gray.shape[0] // b, gray.shape[1] // b
    if _wiped(gray):
        return {"checked": False}
    grain = _grain(gray, b, 0.6)
    level = cv2.resize(gray[:H * b, :W * b], (W, H), interpolation=cv2.INTER_AREA)
    usable = (level > 25) & (level < 245)             # black and blown-out areas carry no grain
    photo = np.zeros((H, W), bool)
    photo[y // b:(y + h) // b + 1, x // b:(x + w) // b + 1] = True
    paper = np.zeros((H, W), bool)
    paper[max(0, y // b - 2):(y + h) // b + 2, int(x + 1.8 * w) // b:int(x + 5 * w) // b] = True
    photo, paper = grain[photo & usable], grain[paper & usable]
    if photo.size < 12 or paper.size < 12:
        return {"checked": False}
    ratio = float((np.percentile(photo, 25) + 0.15) / (np.percentile(paper, 25) + 0.15))
    status = "MISMATCH" if ratio >= NOISE_MISMATCH else "DOUBT" if ratio >= NOISE_DOUBT else "MATCH"
    return {"checked": True, "ratio": round(ratio, 2), "status": status}
