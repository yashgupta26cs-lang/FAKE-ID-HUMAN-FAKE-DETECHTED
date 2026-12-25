"""Stage 2: read the text, then check it with mathematics.

Passport Mode reads the two-line Machine Readable Zone (MRZ) at the bottom of a passport page and
verifies its check digits (ICAO Doc 9303). General Photo ID Mode reads labelled fields and checks
that they make sense together, because most ID cards carry no check digits.
"""

import os
import re
import subprocess
from datetime import date
from difflib import SequenceMatcher

import cv2
import pytesseract

from . import FAIL, PASS, REVIEW, detail, finding, module_result

TITLE = "Text and MRZ"
OCR_TIMEOUT = 45        # seconds; Render's free tier has about a tenth of a CPU core


# --------------------------------------------------------------------------- #
# Tesseract, called without temporary files
# --------------------------------------------------------------------------- #
def run_tesseract(gray, *options):
    """Send an image to Tesseract through a pipe and return its text.

    pytesseract.image_to_string() saves every image to a temporary file on disk first, which
    would break the Privacy Shield promise. Tesseract can also read from standard input, so the
    picture goes from this process's RAM straight into Tesseract's RAM. pytesseract still tells
    us where the program is installed.
    """
    ok, png = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        return ""
    command = [pytesseract.pytesseract.tesseract_cmd, "stdin", "stdout",
               "--oem", "1", "-l", "eng", "--dpi", "300", *options]
    environment = dict(os.environ, OMP_THREAD_LIMIT="1")    # one thread: less RAM, less CPU
    done = subprocess.run(command, input=png.tobytes(), stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=OCR_TIMEOUT, env=environment, check=True)
    return done.stdout.decode("utf-8", "replace")


def tesseract_version():
    """Version text for the health check, or None when Tesseract is not installed."""
    try:
        return str(pytesseract.get_tesseract_version()).split()[0]
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Privacy
# --------------------------------------------------------------------------- #
def normalise_number(number):
    return re.sub(r"[^A-Z0-9]", "", (number or "").upper())


def mask_number(number):
    """'UT5534821' -> 'XXXX-XXXX-4821'. Short numbers show fewer characters."""
    clean = normalise_number(number)
    if not clean:
        return ""
    visible = 4 if len(clean) >= 8 else 2 if len(clean) >= 5 else 0
    return "XXXX-XXXX-" + (clean[-visible:] if visible else "XXXX")


# --------------------------------------------------------------------------- #
# ICAO Doc 9303 check digits
# --------------------------------------------------------------------------- #
def icao_value(char):
    """0-9 count as themselves, A-Z as 10-35, and the filler '<' as 0."""
    if "0" <= char <= "9":
        return ord(char) - ord("0")
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    return 0


def icao_check_digit(text):
    """The Modulo-10 check digit with the repeating weights 7, 3, 1.

    HOW: multiply each character's value by 7, 3, 1, 7, 3, 1, ... add everything up, and keep
    the last digit of the sum (the remainder after dividing by 10).

    WHY 7, 3 AND 1: none of them shares a factor with 10. Changing one digit by d changes the sum
    by 7d, 3d or 1d, and none of those can be a multiple of 10 when d is 1 to 9. So every single
    changed digit gives a different check digit. Because neighbours have different weights, most
    swaps of two neighbouring characters are caught as well.

    THE LIMIT: letters run up to 35, so two characters whose values differ by exactly 10, 20 or 30
    (such as 0 and A, or 1 and B) give the same result. And a forger who knows this formula can
    recompute the digit. A correct check digit is necessary for a real passport, not proof of one.
    """
    weights = (7, 3, 1)
    return str(sum(icao_value(c) * weights[i % 3] for i, c in enumerate(text)) % 10)


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #
MONTHS = {name: number for number, name in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), start=1)}

DATE_PATTERN = re.compile(
    r"(?<!\d)(?:(?P<y1>(?:19|20)\d{2})[-/. ](?P<m1>\d{1,2})[-/. ](?P<d1>\d{1,2})"
    r"|(?P<d2>\d{1,2})\s?[-/. ]\s?(?P<m2>\d{1,2})\s?[-/. ]\s?(?P<y2>(?:19|20)\d{2})"
    r"|(?P<d3>\d{1,2})[-/. ]{0,2}(?P<m3>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*"
    r"[-/., ]{0,2}(?P<y3>(?:19|20)\d{2}))(?!\d)")


def find_dates(text):
    """All real calendar dates in the text, in reading order. 31 FEB is not a date."""
    dates = []
    for match in DATE_PATTERN.finditer(text.upper()):
        parts = match.groupdict()
        for i in "123":
            if parts["y" + i]:
                month = parts["m" + i]
                month = MONTHS.get(month) or int(month)
                try:
                    dates.append(date(int(parts["y" + i]), month, int(parts["d" + i])))
                except ValueError:
                    pass
    return dates


def mrz_date(yymmdd, is_birth, today):
    """MRZ years have two digits. A birth year cannot lie in the future; an expiry year is 20xx."""
    try:
        year = 2000 + int(yymmdd[:2])
        if is_birth and year > today.year:
            year -= 100
        return date(year, int(yymmdd[2:4]), int(yymmdd[4:6]))
    except ValueError:
        return None


def show_date(value):
    return value.strftime("%d %b %Y") if value else ""


# --------------------------------------------------------------------------- #
# Passport Mode: finding and parsing the MRZ
# --------------------------------------------------------------------------- #
TO_DIGIT = str.maketrans("OQDILZSBG", "000112586")
TO_LETTER = str.maketrans("01258", "OIZSB")
MRZ_OPTIONS = ("--psm", "6", "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<",
               "-c", "load_system_dawg=0", "-c", "load_freq_dawg=0")
LINE2_FIELDS = (            # name, label, start, end, position of the check digit
    ("number", "Document number", 0, 9, 9),
    ("dob", "Date of birth", 13, 19, 19),
    ("expiry", "Expiry date", 21, 27, 27),
)


def mrz_images(bgr):
    """Yield differently prepared pictures of the MRZ area, cheapest and most likely first."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height = gray.shape[0]
    band = gray[int(height * 0.72):]
    yield cv2.resize(band, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    # The same band as pure black on white, so that shadows and background patterns vanish.
    big = cv2.resize(band, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    yield cv2.adaptiveThreshold(cv2.GaussianBlur(big, (3, 3), 0), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 18)
    # A taller area, in case the passport does not fill the photo.
    yield cv2.resize(gray[int(height * 0.45):], None, fx=1.7, fy=1.7, interpolation=cv2.INTER_CUBIC)


def _shape_line2(line):
    """Put a raw OCR line into the 44-character layout of MRZ line 2, or return None.

    Positions that must hold digits are corrected for look-alike letters (O -> 0, I -> 1). The
    document number may hold both, so it is left exactly as read.
    """
    best = None
    for offset in range(0, max(1, min(3, len(line) - 43))):
        text = line[offset:]
        if len(text) < 30:
            break
        # OCR often miscounts the long run of '<'. The first 28 characters and the final check
        # digit are what matters, so rebuild the optional field to its fixed length of 15.
        optional = text[28:-1]
        optional = (optional + "<" * 15)[:15]
        shaped = (text[:9] + text[9].translate(TO_DIGIT) + text[10:13].translate(TO_LETTER)
                  + text[13:20].translate(TO_DIGIT) + text[20] + text[21:28].translate(TO_DIGIT)
                  + optional + text[-1].translate(TO_DIGIT))
        if not (shaped[13:19] + shaped[21:27]).isdigit() or shaped[20] not in "MFX<":
            continue
        good = sum(row["ok"] for row in check_line2(shaped))
        if best is None or good > best[0]:
            best = (good, shaped)
    return best[1] if best else None


def check_line2(line2):
    """Verify the four check digits of a 44-character line 2 that every passport must carry."""
    rows = []
    for name, label, start, end, position in LINE2_FIELDS:
        data, printed = line2[start:end], line2[position]
        computed = icao_check_digit(data)
        rows.append({"name": name, "label": label, "data": data, "printed": printed,
                     "computed": computed, "ok": printed == computed})
    # The composite digit covers number, birth date, expiry and optional data together,
    # including their own check digits. Editing any of them breaks two digits, not one.
    data = line2[0:10] + line2[13:20] + line2[21:43]
    computed = icao_check_digit(data)
    rows.append({"name": "composite", "label": "Whole line (composite)", "data": data,
                 "printed": line2[43], "computed": computed, "ok": line2[43] == computed})
    return rows


def _fix_lookalikes(line2):
    """In OCR-B print, O and 0 (and I and 1) can look identical in the document number.

    If the number fails its check digit, try swapping only those pairs. A swap is accepted only
    when it satisfies the number's digit AND the composite digit at the same time.
    """
    if check_line2(line2)[0]["ok"]:
        return line2
    swaps = {"O": "0", "0": "O", "I": "1", "1": "I"}
    for i, char in enumerate(line2[:9]):
        if char in swaps:
            candidate = line2[:i] + swaps[char] + line2[i + 1:]
            rows = check_line2(candidate)
            if rows[0]["ok"] and rows[3]["ok"]:
                return candidate
    return line2


def parse_mrz_text(text):
    """Find MRZ lines in OCR output. Returns (line 1 or None, line 2 or None)."""
    lines = [re.sub(r"[^A-Z0-9<]", "", raw.upper()) for raw in text.splitlines()]
    lines = [line for line in lines if len(line) >= 30]
    line1 = line2 = None
    for line in lines:
        start = re.search(r"P[A-Z<][A-Z<]{3}[A-Z]+<", line[:20])
        if line1 is None and start and start.start() <= 2:
            line1 = line[start.start():]
            continue
        shaped = _shape_line2(line)
        if shaped and (line2 is None or sum(r["ok"] for r in check_line2(shaped))
                       > sum(r["ok"] for r in check_line2(line2))):
            line2 = shaped
    return line1, _fix_lookalikes(line2) if line2 else None


def parse_line1(line1):
    """'P<UTOVALE<<MIRA<ELISE<<<' -> ('UTO', 'VALE', 'MIRA ELISE')."""
    if not line1:
        return "", "", ""
    parts = line1[5:].split("<<")
    surname = parts[0].replace("<", " ").strip()
    given = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
    return line1[2:5].replace("<", ""), surname, given


def read_mrz(bgr):
    """Read the MRZ, repeating with other image preparations while something does not add up.

    A failed check digit has two possible causes: somebody edited the document, or the OCR misread
    a character. Only the first is fraud. An edit is printed on the document, so every reading
    shows it. A misreading usually changes with the image preparation. A failure therefore counts
    as confirmed only when two separate readings show exactly the same characters.
    """
    line1, readings = None, []
    for image in mrz_images(bgr):
        found1, found2 = parse_mrz_text(run_tesseract(image, *MRZ_OPTIONS))
        line1 = line1 or found1
        if not found2:
            continue
        rows = check_line2(found2)
        if all(row["ok"] for row in rows):
            return {"line1": line1, "line2": found2, "rows": rows, "confirmed": True}
        failing = [(r["name"], r["data"], r["printed"]) for r in rows[:3] if not r["ok"]]
        failing = failing or [("composite", rows[3]["data"], rows[3]["printed"])]
        for earlier in readings:
            if earlier["failing"] == failing:
                return {"line1": line1, "line2": found2, "rows": rows, "confirmed": True}
        readings.append({"line2": found2, "rows": rows, "failing": failing})
    if readings:
        best = max(readings, key=lambda r: sum(row["ok"] for row in r["rows"]))
        return {"line1": line1, "line2": best["line2"], "rows": best["rows"], "confirmed": False}
    return {"line1": line1, "line2": None, "rows": [], "confirmed": False}


# --------------------------------------------------------------------------- #
# Labelled fields (general IDs, and the printed part of a passport)
# --------------------------------------------------------------------------- #
LABELS = (
    ("dob", r"DATE\s*OF\s*BIRTH|BIRTH\s*DATE|D\.?\s?O\.?\s?B\b\.?|\bBORN\b"),
    ("expiry", r"DATE\s*OF\s*EXPIRY|EXPIRY\s*DATE|EXPIRATION(?:\s*DATE)?|EXPIRY|EXPIRES|"
               r"VALID\s*(?:UNTIL|TILL|UPTO|UP\s*TO|THRU|THROUGH|TO)|VALIDITY|\bEXP\b\.?"),
    ("issue", r"DATE\s*OF\s*ISSUE|ISSUE\s*DATE|ISSUED\s*ON|\bISSUED\b|\bDOI\b"),
    ("nationality", r"NATIONALITY|CITIZENSHIP"),
    ("surname", r"SURNAME|LAST\s*NAME|FAMILY\s*NAME"),
    ("given", r"GIVEN\s*NAMES?|FIRST\s*NAMES?|FORENAMES?"),
    ("other", r"FATHER'?S?\s*NAME|MOTHER'?S?\s*NAME|GUARDIAN'?S?\s*NAME|PLACE\s*OF\s*BIRTH|"
              r"\bSEX\b|\bGENDER\b|AUTHORITY|\bCLASS\b|COURSE|DEPARTMENT|PROGRAMME|ADDRESS|BLOOD\s*GROUP"),
    ("name", r"(?:FULL|STUDENT|HOLDER|CARD\s*HOLDER)?\s*\bNAME\b"),
    ("number", r"(?:PASSPORT|LICEN[CS]E|\bDL\b|\bID\b|IDENTITY|CARD|STUDENT|ROLL|REGISTRATION|\bREG\b\.?|"
               r"ENROL?LMENT|DOCUMENT|PERMANENT\s*ACCOUNT|\bPAN\b|AADHAAR|EMPLOYEE)\s*(?:CARD\s*)?"
               r"(?:ID\s*)?(?:NUMBER|NO\b\.?|#|ID\b(?!\s*(?:NO|NUM|#)))|\bUSN\b"),
)
LABEL_PATTERN = re.compile("|".join("(?P<%s>%s)" % pair for pair in LABELS))
KNOWN_NUMBERS = (           # number formats that are recognisable even without a label
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("Indian driving licence", re.compile(r"\b[A-Z]{2}[- ]?\d{2}[- ]?(?:19|20)\d{2}[- ]?\d{7}\b")),
    ("Aadhaar", re.compile(r"\b[2-9]\d{3} \d{4} \d{4}\b")),
)


def read_lines(gray, psm="4"):
    """OCR with positions. Returns lines, each a list of (text, left, top, right, bottom)."""
    lines = {}
    for row in run_tesseract(gray, "--psm", psm, "tsv").splitlines()[1:]:
        cells = row.split("\t")
        if len(cells) < 12 or not cells[11].strip() or float(cells[10]) < 20:
            continue
        left, top, width, height = map(int, cells[6:10])
        lines.setdefault(tuple(cells[2:5]), []).append(
            (cells[11].strip().upper(), left, top, left + width, top + height))
    # Tesseract may report columns side by side as separate lines. Join lines of the same height.
    merged = []
    for words in sorted(lines.values(), key=lambda w: w[0][2]):
        middle = sum(w[2] + w[4] for w in words) / (2 * len(words))
        for other in merged:
            other_middle = (other["top"] + other["bottom"]) / 2
            top, bottom = min(w[2] for w in words), max(w[4] for w in words)
            if other["top"] < middle < other["bottom"] and top < other_middle < bottom:
                other["words"] += words
                break
        else:
            merged.append({"words": list(words), "top": min(w[2] for w in words),
                           "bottom": max(w[4] for w in words)})
    return [sorted(line["words"], key=lambda w: w[1]) for line in merged]


def _join(words):
    return " ".join(w[0] for w in words)


def extract_fields(lines):
    """Pair every known label with its value, which sits to its right or directly below it."""
    fields = {}
    for index, words in enumerate(lines):
        text, starts = "", []
        for word in words:
            starts.append(len(text))
            text += word[0] + " "
        labels = list(LABEL_PATTERN.finditer(text))
        for k, match in enumerate(labels):
            name = match.lastgroup
            if name in fields or name == "other":
                continue
            stop = labels[k + 1].start() if k + 1 < len(labels) else len(text)
            value = text[match.end():stop].strip(" :;.-|/")
            if len(value) < 2:
                # Nothing to the right: take the words below, up to where the next label starts.
                first = max(i for i, s in enumerate(starts) if s <= match.start())
                left = words[first][1] - 25
                right = 10 ** 6
                if k + 1 < len(labels):
                    following = max(i for i, s in enumerate(starts) if s <= labels[k + 1].start())
                    right = words[following][1] - 15
                size = words[first][4] - words[first][2]
                value = ""
                for below in lines[index + 1:index + 3]:
                    if below[0][2] - words[first][4] > 4 * max(size, 12):
                        break
                    value = _join([w for w in below if left <= w[1] < right]).strip(" :;.-|/")
                    if value and not LABEL_PATTERN.match(value):
                        break
                    value = ""
            if name in ("dob", "expiry", "issue"):
                dates = find_dates(value)
                if dates:
                    fields[name] = dates[0]
            elif name == "number":
                number = re.match(r"[A-Z0-9][A-Z0-9 /\-]{3,24}", value)
                if number and sum(c.isdigit() for c in number.group()) >= 3:
                    fields[name] = number.group().strip(" -/")
            elif re.search(r"[A-Z]{2}", value):
                fields[name] = re.sub(r"[^A-Z .'\-]", "", value).strip(" .-'")
    if "name" not in fields and (fields.get("surname") or fields.get("given")):
        fields["name"] = " ".join(filter(None, (fields.get("given"), fields.get("surname"))))
    return fields


# --------------------------------------------------------------------------- #
# The two modes
# --------------------------------------------------------------------------- #
def _public_fields(name="", number="", dob=None, expiry=None, nationality=""):
    return {"name": name, "document_number_masked": mask_number(number),
            "date_of_birth": show_date(dob), "expiry_date": show_date(expiry),
            "nationality": nationality}


def _check_expiry(expiry, today, details, findings):
    if expiry and expiry < today:
        details.append(detail("Validity", "Expired on %s" % show_date(expiry), REVIEW))
        findings.append(finding("EXPIRED", "The document expired on %s." % show_date(expiry)))
    elif expiry:
        details.append(detail("Validity", "Valid until %s" % show_date(expiry)))


def _finish(details, findings, fail_summary, review_summary, pass_summary, fraud_codes):
    codes = {f["code"] for f in findings}
    if codes & fraud_codes:
        return module_result("ocr_mrz", TITLE, FAIL, 0.0, fail_summary, details, findings)
    if codes:
        return module_result("ocr_mrz", TITLE, REVIEW, 0.5, review_summary, details, findings)
    return module_result("ocr_mrz", TITLE, PASS, 1.0, pass_summary, details, findings)


def screen_passport(bgr, today):
    """Passport Mode. Returns (module result, public fields, full document number)."""
    mrz = read_mrz(bgr)
    if not mrz["line2"]:
        result = module_result(
            "ocr_mrz", TITLE, REVIEW, 0.3,
            "No two-line machine readable zone could be read. Show the whole passport photo page, or "
            "switch to General Photo ID if this is a card.",
            [detail("Machine readable zone", "Not found", REVIEW)],
            [finding("MRZ_UNREADABLE", "The machine readable zone could not be read.")])
        return result, _public_fields(), ""

    line2, rows = mrz["line2"], mrz["rows"]
    issuer, surname, given = parse_line1(mrz["line1"])
    number = line2[:9].replace("<", "")
    nationality = line2[10:13].replace("<", "") or issuer
    dob, expiry = mrz_date(line2[13:19], True, today), mrz_date(line2[21:27], False, today)
    details, findings = [], []

    broken = [row for row in rows if not row["ok"]]
    for row in rows:
        shown = {"number": mask_number(number), "dob": show_date(dob) or row["data"],
                 "expiry": show_date(expiry) or row["data"], "composite": "all fields"}[row["name"]]
        text = ("%s: check digit %s is correct" % (shown, row["printed"]) if row["ok"] else
                "%s: printed check digit %s, calculated %s" % (shown, row["printed"], row["computed"]))
        details.append(detail(row["label"], text,
                              PASS if row["ok"] else FAIL if mrz["confirmed"] else REVIEW,
                              private=row["name"] == "dob"))
    if broken and mrz["confirmed"]:
        names = [r["label"].lower() for r in broken if r["name"] != "composite"] or ["composite line"]
        findings.append(finding("MRZ_CHECK_FAILED", "The %s does not match its check digit."
                                % " and ".join(names)))
    elif broken:
        findings.append(finding("MRZ_AMBIGUOUS", "The machine readable zone read differently each time, "
                                                 "so its check digits could not be confirmed."))

    # Compare with the dates printed for people. A forger may change only one of the two places.
    height = bgr.shape[0]
    upper = cv2.cvtColor(bgr[:int(height * 0.8)], cv2.COLOR_BGR2GRAY)
    lines = read_lines(cv2.resize(upper, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC))
    printed = extract_fields(lines)
    all_dates = find_dates("\n".join(_join(words) for words in lines))
    for key, label, expected in (("dob", "Printed birth date", dob), ("expiry", "Printed expiry date", expiry)):
        if expected and expected in all_dates:
            details.append(detail(label, "Same as in the machine readable zone"))
        elif expected and printed.get(key):
            details.append(detail(label, "%s, but the machine readable zone says %s"
                                  % (show_date(printed[key]), show_date(expected)), REVIEW,
                                  private=key == "dob"))
            findings.append(finding("PRINT_MISMATCH", "%s differs from the machine readable zone." % label))
        else:
            details.append(detail(label, "Could not be read, so not compared"))

    if mrz["confirmed"] and not broken:
        if not dob or not expiry:
            findings.append(finding("IMPOSSIBLE_DATES", "The machine readable zone holds a date that "
                                                        "does not exist in the calendar."))
            details.append(detail("Calendar", "Contains an impossible date", FAIL))
        elif dob >= expiry:
            findings.append(finding("IMPOSSIBLE_DATES", "The document expires before its holder was born."))
            details.append(detail("Calendar", "Expiry is before birth", FAIL))
    _check_expiry(expiry, today, details, findings)

    result = _finish(
        details, findings,
        "The machine readable zone fails its own mathematics. At least one character was changed after "
        "the check digits were calculated.",
        "The text was read, but something needs a person's attention: %s" % (
            findings[0]["message"] if findings else ""),
        "All four ICAO check digits are correct and the dates make sense.",
        {"MRZ_CHECK_FAILED", "IMPOSSIBLE_DATES"})
    if "IMPOSSIBLE_DATES" in {f["code"] for f in findings}:
        result["summary"] = "The machine readable zone holds dates that cannot be true."
    # OCR sometimes reads the filler '<' as K or X ("MIRA<ELISE" -> "MIRAKELISE"). Names have no
    # check digit, so prefer the name printed for people when the two are nearly the same.
    name = (given + " " + surname).strip()
    printed_name = printed.get("name", "")
    if printed_name and (not name or SequenceMatcher(None, name, printed_name).ratio() > 0.8):
        name = printed_name
    return result, _public_fields(name, number, dob, expiry, nationality), number


def _date_conflicts(fields, today):
    """Things that cannot be true on a genuine card. Returns {rule: explanation}."""
    dob, issue, expiry = fields.get("dob"), fields.get("issue"), fields.get("expiry")
    problems = {}
    if dob and dob > today:
        problems["dob_future"] = "The birth date lies in the future."
    if dob and today.year - dob.year > 120:
        problems["dob_age"] = "The holder would be more than 120 years old."
    if dob and issue and issue <= dob:
        problems["issue_birth"] = "The card was issued before its holder was born."
    if issue and expiry and expiry <= issue:
        problems["expiry_issue"] = "The card expires before it was issued."
    if dob and expiry and expiry <= dob:
        problems["expiry_birth"] = "The card expires before its holder was born."
    if issue and issue > today:
        problems["issue_future"] = "The issue date lies in the future."
    return problems


def screen_general_id(bgr, today):
    """General Photo ID Mode. Returns (module result, public fields, full document number)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    lines = read_lines(big)
    fields = extract_fields(lines)
    everything = "\n".join(_join(words) for words in lines)

    kind = ""
    for label, pattern in KNOWN_NUMBERS:
        match = pattern.search(everything)
        if match:
            kind = label
            fields.setdefault("number", match.group())
            break

    number, name = fields.get("number", ""), fields.get("name", "")
    dob, issue, expiry = fields.get("dob"), fields.get("issue"), fields.get("expiry")
    details = [
        detail("Name", "Found" if name else "Not found", PASS if name else REVIEW),
        detail("Document number", (mask_number(number) + (", %s format" % kind if kind else ""))
               if number else "Not found", PASS if number else REVIEW),
        detail("Date of birth", show_date(dob) or "Not found on this card", private=True),
        detail("Issue date", show_date(issue) or "Not found on this card"),
        detail("Expiry date", show_date(expiry) or "Not found on this card"),
    ]
    findings = []
    if not number or not (name or dob):
        findings.append(finding("FIELDS_MISSING", "The number and the holder's details could not both be read."))

    problems = _date_conflicts(fields, today)
    if problems:
        # As with the MRZ, make sure this is not a misreading: read the card again, prepared in a
        # different way, and count only conflicts that both readings show.
        second = cv2.adaptiveThreshold(big, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
        again = _date_conflicts(extract_fields(read_lines(second)), today)
        for rule, message in problems.items():
            confirmed = rule in again
            details.append(detail("Date logic", message, FAIL if confirmed else REVIEW))
            findings.append(finding("IMPOSSIBLE_DATES" if confirmed else "DATES_UNCLEAR", message))
    elif sum(1 for d in (dob, issue, expiry) if d) >= 2:
        details.append(detail("Date logic", "Birth, issue and expiry are in a possible order"))
    if not problems:
        _check_expiry(expiry, today, details, findings)

    result = _finish(
        details, findings,
        "The dates on this card contradict each other.",
        "The card was read, but something needs a person's attention: %s" % (
            findings[0]["message"] if findings else ""),
        "The fields are readable and consistent. Cards like this carry no check digit that can be "
        "recalculated, so this is weaker proof than a passport MRZ.",
        {"IMPOSSIBLE_DATES"})
    return result, _public_fields(name, number, dob, expiry, fields.get("nationality", "")), number
