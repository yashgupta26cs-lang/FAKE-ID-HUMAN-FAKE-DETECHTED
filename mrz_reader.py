"""
Machine-readable zone reader
============================

Finds the MRZ lines on a page, straightens them and reads each line on its own with
Tesseract. Reading one straight, evenly lit, well-sized line at a time is far more reliable
than reading the whole band at once, and it works on tilted scans and phone photos.

``read_lines`` can be called for several image treatments. Independent reads let the caller
tell two situations apart:

  * the reads agree and a check digit is wrong  -> the printed MRZ really is wrong
  * the reads disagree                          -> the photo is hard to read, ask for a new one
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

LINE_CONFIG = "--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
BAND_TOP = 0.60               # the MRZ sits in the lowest 40% of a data page / card scan
WORK_WIDTH = 1000             # line finding runs on a copy this wide
MAX_TILT = 6.0                # degrees searched when straightening
TREATMENTS = 3                # number of different image treatments _treat() knows

# A letter and a digit that look alike in print. OCR mixes these up; a forger who changes a
# birth date or an expiry date swaps digits for digits, which is never "corrected" here.
LOOKALIKES = {"0": "OQD", "O": "0", "Q": "0", "D": "0", "1": "IL", "I": "1", "L": "1", "J": "1", "2": "Z",
              "Z": "27", "5": "S", "S": "5", "8": "B", "B": "8", "6": "G", "G": "6", "7": "Z"}


def _ink(gray: np.ndarray) -> np.ndarray:
    """Dark print as 255 on 0, independent of uneven light."""
    side = max(15, gray.shape[1] // 40) | 1
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    hat = cv2.subtract(cv2.GaussianBlur(background, (side, side), 0), gray)
    _, ink = cv2.threshold(hat, max(40, int(np.percentile(hat, 99.5) * 0.45)), 255, cv2.THRESH_BINARY)
    return ink


def _tilt(ink: np.ndarray) -> float:
    """Angle that makes the text rows sharpest (highest row-profile variance)."""
    small = cv2.resize(ink, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = small.shape

    def sharpness(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rows = cv2.warpAffine(small, m, (w, h)).sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(rows)).sum())

    best = max(np.arange(-MAX_TILT, MAX_TILT + 0.1, 0.5), key=sharpness)
    return float(max(np.arange(best - 0.4, best + 0.41, 0.1), key=sharpness))


def find_lines(bgr: np.ndarray) -> List[np.ndarray]:
    """Greyscale crops of the 2 (passport, visa) or 3 (ID card) MRZ lines, top to bottom."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    band = gray[int(gray.shape[0] * BAND_TOP):]
    scale = WORK_WIDTH / band.shape[1]
    small = cv2.resize(band, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    angle = _tilt(_ink(small))
    if abs(angle) >= 0.1:
        def turn(img: np.ndarray) -> np.ndarray:
            h, w = img.shape
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        small, band = turn(small), turn(band)
    # Join the glyphs of a line into one long bar; MRZ lines run across most of the page
    bars = cv2.morphologyEx(_ink(small), cv2.MORPH_CLOSE, np.ones((1, 41), np.uint8))
    bars = cv2.morphologyEx(bars, cv2.MORPH_OPEN, np.ones((3, 25), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bars, connectivity=8)
    found = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n)
             if stats[i, 2] >= 0.5 * WORK_WIDTH and 9 <= stats[i, 3] <= 70]
    found.sort(key=lambda b: b[1])
    if not found:
        return []
    last = found[-1]
    lines = [b for b in found if abs(b[2] - last[2]) < 0.10 * WORK_WIDTH and abs(b[0] - last[0]) < 0.05 * WORK_WIDTH][-3:]
    crops = []
    for x, y, w, h in lines:
        px, py = 14, max(4, int(h * 0.30))
        y0, y1 = max(0, y - py), min(small.shape[0], y + h + py)
        x0, x1 = max(0, x - px), min(small.shape[1], x + w + px)
        crops.append(band[int(y0 / scale):int(y1 / scale), int(x0 / scale):int(x1 / scale)])
    return crops


def _treat(line: np.ndarray, treatment: int) -> np.ndarray:
    """One way of preparing a line for OCR. Different treatments make different mistakes."""
    height = (64, 48, 80)[treatment]
    s = height / line.shape[0]
    img = cv2.resize(line, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    background = cv2.GaussianBlur(cv2.dilate(img, np.ones((25, 25), np.uint8)), (0, 0), 15)
    img = cv2.divide(img, background, scale=250)
    if treatment == 1:
        img = cv2.addWeighted(img, 1.6, cv2.GaussianBlur(img, (0, 0), 1.5), -0.6, 0)
    elif treatment == 2:
        _, img = cv2.threshold(cv2.GaussianBlur(img, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(img, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=250)


def _ocr(line: np.ndarray, treatment: int) -> str:
    text = pytesseract.image_to_string(_treat(line, treatment), config=LINE_CONFIG)
    return re.sub(r"[^A-Z0-9<]", "", text.upper().replace(" ", ""))


def read_lines(lines: List[np.ndarray], treatment: int = 0) -> List[str]:
    """OCR every line crop with one image treatment."""
    return [_ocr(line, treatment) for line in lines]


def _read_data_part(line: np.ndarray, cells: int, total: int, whole: str) -> str:
    """OCR only the first ``cells`` of ``total`` equally wide cells. Next to a long run of '<' the
    OCR engine tends to swallow the last digit; cutting the run off brings that digit back. The
    rest of the line is taken from ``whole``, an earlier read of the full line."""
    columns = np.where(_ink(line).max(axis=0) > 0)[0]
    if columns.size < 2:
        return whole
    x0, x1 = int(columns[0]), int(columns[-1])
    cut = int(x0 + (x1 - x0) * (cells - 0.05) / (total - 0.2))
    return _ocr(line[:, :cut], 0).rstrip("<").ljust(cells, "<") + _place(whole, total)[cells:]


# --------------------------------------------------------------------------- #
# From raw OCR strings to a checked MRZ
# --------------------------------------------------------------------------- #
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1", "T": "1", "Z": "2",
             "S": "5", "B": "8", "G": "6", "A": "4"}
# Pairs OCR prints for one glyph ('0' -> 'O0'); only these are ever shortened to one character
_DOUBLES = ("0O", "0Q", "OQ", "IJ", "IL", "1I", "1L", "1J", "KI", "7Z", "2Z", "5S", "8B", "6G")
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A"}

# kind -> length, digit cells, letter cells, sex cell and checked fields (start, end, check-digit cell)
_LAYOUTS = {
    "TD3": dict(length=44, digits=[9, *range(13, 20), *range(21, 28), 43], letters=[10, 11, 12], sex=20,
                fields={"document_number": (0, 9, 9), "date_of_birth": (13, 19, 19), "expiry_date": (21, 27, 27)}),
    "MRV-A": dict(length=44, digits=[9, *range(13, 20), *range(21, 28)], letters=[10, 11, 12], sex=20,
                  fields={"document_number": (0, 9, 9), "date_of_birth": (13, 19, 19), "expiry_date": (21, 27, 27)}),
    # TD1: lines 1 and 2 are handled as one string of 60 cells
    "TD1": dict(length=60, digits=[14, *range(30, 37), *range(38, 45), 59], letters=[45, 46, 47], sex=37,
                fields={"document_number": (5, 14, 14), "date_of_birth": (30, 36, 36), "expiry_date": (38, 44, 44)}),
}


def check_digit(data: str) -> str:
    """ICAO 9303 check digit (weights 7-3-1, modulo 10)."""
    value = lambda c: int(c) if c.isdigit() else (ord(c) - 55 if "A" <= c <= "Z" else 0)  # noqa: E731
    return str(sum(value(c) * (7, 3, 1)[i % 3] for i, c in enumerate(data)) % 10)


def _composite(kind: str, s: str) -> Optional[Tuple[str, str]]:
    if kind == "TD3":
        return s[0:10] + s[13:20] + s[21:43], s[43]
    if kind == "TD1":
        return s[5:30] + s[30:37] + s[38:45] + s[48:59], s[59]
    return None


def failures(kind: str, s: str) -> List[str]:
    """Names of the checks that do not hold for the data cells ``s``."""
    bad = [name for name, (a, b, c) in _LAYOUTS[kind]["fields"].items() if check_digit(s[a:b]) != s[c]]
    if kind == "TD3" and not (s[28:42].strip("<") == "" and s[42] in "<0") and check_digit(s[28:42]) != s[42]:
        bad.append("optional_data")
    comp = _composite(kind, s)
    if comp and check_digit(comp[0]) != comp[1]:
        bad.append("composite")
    return bad


def _place(line: str, length: int) -> str:
    """Bring a line to its fixed length by growing or shrinking its longest run of fillers."""
    runs = sorted(re.finditer(r"<{2,}", line), key=lambda m: m.end() - m.start(), reverse=True)
    if len(line) == length or not runs:
        return line[:length].ljust(length, "<")
    a, b = runs[0].span()
    return (line[:a] + "<" * max(1, b - a + length - len(line)) + line[b:])[:length].ljust(length, "<")


def _repair(kind: str, s: str) -> str:
    """Letters where only digits can stand (and the reverse) are OCR slips: O -> 0, 0 -> O."""
    spec, cells = _LAYOUTS[kind], list(s)
    for i in spec["digits"]:
        cells[i] = _TO_DIGIT.get(cells[i], cells[i])
    for i in spec["letters"]:
        cells[i] = _TO_LETTER.get(cells[i], cells[i])
    if cells[spec["sex"]] not in "MFX<":
        cells[spec["sex"]] = {"H": "M", "N": "M", "E": "F", "P": "F"}.get(cells[spec["sex"]], "<")
    return "".join(cells)


def _settle(kind: str, line: str, before: str = "") -> str:
    """Best fixed-length reading of one OCR line. OCR sometimes prints a glyph twice ('0' -> 'O0'),
    so the reading with one glyph removed is tried too when the plain one fails its checks."""
    length = _LAYOUTS[kind]["length"] - len(before)
    best = _repair(kind, before + _place(line, length))
    best_bad = len(failures(kind, best))
    if not best_bad:
        return best

    def shorter(text: str, cells: int, size: int) -> List[str]:
        data = (re.search(r"<{3,}", text) or re.search(r"$", text)).start()
        doubled = [i for i in range(data) if any(text[i:i + 2] == a + b or text[i:i + 2] == b + a for a, b in _DOUBLES)
                   or (text[i:i + 2] == text[i] * 2 and text[i] in "0OIJL1")]
        return [_place(text[:k] + text[k + 1:], size) for i in doubled for k in (i, i + 1)] if data > cells else []

    tops = [before] + (shorter(before, 15, 30) if before else [])
    ends = [_place(line, length)] + shorter(line, 18 if kind == "TD1" else 28, length)
    for top in tops:
        for end in ends:
            trial = _repair(kind, top + end)
            bad = len(failures(kind, trial))
            if bad < best_bad:
                best, best_bad = trial, bad
    return best


def _fix_number(kind: str, s: str, reads: List[str]) -> str:
    """Undo letter/digit look-alikes in the document number, the only checked field that mixes both.
    A cell may change to what another read saw there or, in a number that mixes letters and digits,
    between 0/O and 1/I/L/J. Digits are never swapped for digits, so an altered digit stays altered."""
    a, b, c = _LAYOUTS[kind]["fields"]["document_number"]
    number = s[a:b]
    mixed = sum(ch.isalpha() for ch in number[1:]) >= 1
    options: List[Tuple[int, str, bool]] = []
    for i, ch in enumerate(number):
        seen = {r[a + i] for r in reads if r[a + i] in LOOKALIKES.get(ch, "")}
        if ch.isalpha() and _TO_DIGIT.get(ch):
            seen.add(_TO_DIGIT[ch])
        sure = set(seen)
        if mixed and ch in "01":
            seen.update("O" if ch == "0" else "IJL")
        if mixed and ch == "I":
            seen.add("J")
        options += [(i, alt, alt in sure) for alt in sorted(seen, key=lambda x: x not in sure) if alt != ch]
    options.sort(key=lambda o: not o[2])
    backed = [o for o in options if o[2]]        # two changes at once only when other reads back both
    trials = [[o] for o in options] + [[p, q] for k, p in enumerate(backed) for q in backed[k + 1:] if p[0] != q[0]]
    for changes in trials:
        cells = list(number)
        for i, alt, _ in changes:
            cells[i] = alt
        if check_digit("".join(cells)) == s[c]:
            return s[:a] + "".join(cells) + s[b:]
    return s


def read_mrz(bgr: np.ndarray) -> Optional[dict]:
    """
    Read and check the MRZ of a straightened page. Returns None when the page has none.

    ``status`` is
      "valid"      every check digit holds
      "wrong"      nearly every read agrees on a field whose check digit does not hold: the print is wrong
      "unreadable" the reads contradict each other: the photo, not the document, is the problem
    """
    crops = find_lines(bgr)
    if len(crops) < 2:
        return None
    reads: List[str] = []
    tops: List[str] = []
    names: List[str] = []
    kind = None
    for attempt in range(TREATMENTS + 1):
        if attempt == 1:                          # second look: the data cells only, without the fillers
            lines = [_read_data_part(crops[0], 15, 30, lines[0]), _read_data_part(crops[1], 18, 30, lines[1]),
                     lines[2]] if kind == "TD1" else [lines[0], _read_data_part(crops[1], 28, 44, lines[1])]
        else:
            lines = read_lines(crops, max(0, attempt - 1))
        if kind is None:
            if sum("<" in t for t in lines) < 2:
                return None
            if len(lines) == 3 and max(len(t) for t in lines) <= 36:
                kind = "TD1"
            elif lines[-2][:1] in ("P", "V") and "<" in lines[-2]:
                kind, crops, lines = ("MRV-A" if lines[-2][0] == "V" else "TD3"), crops[-2:], lines[-2:]
            else:
                return None
        if kind == "TD1":
            top = (lines[0][:1] if lines[0][:1] in ("A", "C") else "I") + "".join(_TO_LETTER.get(c, c) for c in lines[0][1:5]) + lines[0][5:]
            reads.append(_settle(kind, lines[1], _place(top, 30)))
            names.append("".join(_TO_LETTER.get(c, c) for c in _place(lines[2], 30)))
        else:
            tops.append(_place(lines[0][:2] + "".join(_TO_LETTER.get(c, c) for c in lines[0][2:]), 44))
            reads.append(_settle(kind, lines[1]))
        for s in (reads[-1], _fix_number(kind, reads[-1], reads)):
            if not failures(kind, s):
                return _result(kind, s, tops, names, "valid", [])

    # No single read passes: put every field together from a read whose check digit holds for it
    merged = list(max(reads, key=lambda r: -len(failures(kind, r))))
    for a, b, c in _LAYOUTS[kind]["fields"].values():
        for r in reads:
            if check_digit(r[a:b]) == r[c]:
                merged[a:b], merged[c] = r[a:b], r[c]
                break
    last = _LAYOUTS[kind]["length"] - 1
    for r in reads:
        trial = "".join(merged[:last]) + r[last]
        trial = _fix_number(kind, trial, reads)
        if not failures(kind, trial):
            return _result(kind, trial, tops, names, "valid", [])
    s = "".join(merged)
    confirmed = []
    for name in failures(kind, s):
        if name in _LAYOUTS[kind]["fields"]:
            a, b, c = _LAYOUTS[kind]["fields"][name]
            seen = [r[a:b] + r[c] for r in reads]
            # letters in a number can be systematic misreads (0/O, 1/I): that proves nothing
            sure = seen[0].isdigit() or (name == "document_number" and seen[0][1:].isdigit())
            values = [x for x in seen if check_digit(x[:-1]) != x[-1]]
        elif name == "composite":
            seen = values = [r[last] for r in reads]
            sure = failures(kind, s) == ["composite"]
        else:
            seen = values = [r[28:43] for r in reads]
            sure = True
        values = [x for x in values if x[-1] != "<"]
        if sure and values and max(values.count(x) for x in values) >= len(reads) - 1:
            confirmed.append(name)
    return _result(kind, s, tops, names, "wrong" if confirmed else "unreadable", confirmed or failures(kind, s))


def _result(kind: str, s: str, tops: List[str], names: List[str], status: str, bad: List[str]) -> dict:
    lines = [s[:30], s[30:], names[-1]] if kind == "TD1" else [tops[-1], s]
    return {"kind": kind, "lines": lines, "status": status, "failed": bad}
