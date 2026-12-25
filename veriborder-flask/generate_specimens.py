"""Draw the 12 synthetic test specimens with Pillow.

    python generate_specimens.py            # writes ./specimens/

Every name, number and date below is invented, the issuing state is the fictional "Utopia" (the
code UTO is reserved for examples in ICAO Doc 9303), and the faces are computer-generated (see
portraits/ATTRIBUTION.md). Every document carries a SPECIMEN mark.

The app gets no hint about the expected answer. It screens these files exactly like an upload.
"""

import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from forensics.ocr_mrz import icao_check_digit

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "specimens")
SCALE = 2                       # draw at double size, then shrink: gives smooth, print-like text
PASSPORT_SIZE = (1000, 704)     # a TD3 page is 125 x 88 mm
CARD_SIZE = (1000, 630)         # an ID-1 card is 85.6 x 54 mm
INK = (24, 28, 40)
LABEL_INK = (72, 84, 104)

FONT_FILES = {"sans": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "mrz": "OCRB.otf"}


# --------------------------------------------------------------------------- #
# Drawing helpers. All positions are given in final pixels and multiplied by SCALE.
# --------------------------------------------------------------------------- #
def font(kind, size):
    return ImageFont.truetype(os.path.join(HERE, "fonts", FONT_FILES[kind]), int(size * SCALE))


def write(draw, x, y, text, kind="sans", size=20, fill=INK):
    draw.text((x * SCALE, y * SCALE), text, font=font(kind, size), fill=fill)


def paper(size, tint, line_colour, seed):
    """Paper with fine wavy security lines, as printed on real documents."""
    width, height = size[0] * SCALE, size[1] * SCALE
    page = Image.new("RGB", (width, height), tint)
    draw = ImageDraw.Draw(page)
    rng = np.random.default_rng(seed)
    x = np.arange(0, width + 8, 8)
    phase = rng.uniform(0, 6.28)
    for k in range(-2, height // 22 + 2):
        y = k * 22 + 13 * np.sin(x / 95.0 + phase + k * 0.35) + 5 * np.sin(x / 31.0 + k)
        draw.line(list(zip(x.tolist(), y.tolist())), fill=line_colour, width=1)
    return page


def portrait(person, width, height):
    """Crop a synthetic face to passport-photo proportions with a printed look."""
    face = Image.open(os.path.join(HERE, "portraits", "person_%s.png" % person)).convert("RGB")
    crop = int(face.height * width / height)
    left = (face.width - crop) // 2
    face = face.crop((left, 0, left + crop, face.height)).resize((width, height), Image.LANCZOS)
    return ImageEnhance.Color(face).enhance(0.8)


def specimen_mark(page, bottom):
    """A pale diagonal SPECIMEN across the page, kept above `bottom` so the MRZ stays clear."""
    layer = Image.new("RGBA", (page.width, page.height), (0, 0, 0, 0))
    text = Image.new("RGBA", (800 * SCALE, 150 * SCALE), (0, 0, 0, 0))
    write(ImageDraw.Draw(text), 10, 5, "SPECIMEN", "bold", 112, (176, 32, 40, 30))
    text = text.rotate(20, expand=True, resample=Image.BICUBIC)
    layer.paste(text, ((page.width - text.width) // 2, (bottom * SCALE - text.height) // 2))
    page.paste(Image.alpha_composite(page.convert("RGBA"), layer).convert("RGB"))


def mrz_day(iso):
    return iso[2:4] + iso[5:7] + iso[8:10]


def print_day(iso):
    names = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
    return "%s %s %s" % (iso[8:10], names[int(iso[5:7]) - 1], iso[:4])


def passport_mrz(p):
    """Two correct 44-character lines: every check digit follows ICAO Doc 9303."""
    line1 = ("P<UTO" + p["surname"] + "<<" + p["given"].replace(" ", "<")).ljust(44, "<")
    number, birth, expiry = p["number"].ljust(9, "<"), mrz_day(p["dob"]), mrz_day(p["expiry"])
    number += icao_check_digit(number)
    birth += icao_check_digit(birth)
    expiry += icao_check_digit(expiry)
    # An empty optional field is 14 fillers, whose own check digit may also be a filler.
    optional = "<" * 15
    composite = icao_check_digit(number + birth + expiry + optional)
    return line1, number + "UTO" + birth + p["sex"] + expiry + optional + composite


def draw_passport(p, mrz_edit=None):
    """A passport photo page. `mrz_edit` maps a position in line 2 to a wrongly printed character."""
    page = paper(PASSPORT_SIZE, p["tint"], p["lines"], p["seed"])
    draw = ImageDraw.Draw(page)
    write(draw, 45, 28, "UTOPIA", "bold", 30, p["accent"])
    write(draw, 700, 32, "PASSPORT · SPECIMEN", "bold", 20, p["accent"])
    draw.line([(45 * SCALE, 78 * SCALE), (955 * SCALE, 78 * SCALE)], fill=p["accent"], width=3)
    page.paste(portrait(p["face"], 245 * SCALE, 315 * SCALE), (45 * SCALE, 110 * SCALE))

    rows = [
        (330, 105, "Type", "P"), (440, 105, "Country code", "UTO"), (680, 105, "Passport No.", p["number"]),
        (330, 175, "Surname", p["surname"]), (330, 245, "Given names", p["given"]),
        (330, 315, "Nationality", "UTOPIAN"), (680, 315, "Sex", p["sex"]),
        (330, 385, "Date of birth", print_day(p["dob"])), (680, 385, "Place of birth", p["place"]),
        (330, 455, "Date of issue", print_day(p["issue"])), (680, 455, "Date of expiry", print_day(p["expiry"])),
    ]
    for x, y, label, value in rows:
        write(draw, x, y, label, "sans", 15, LABEL_INK)
        write(draw, x, y + 22, value, "bold", 23)
    specimen_mark(page, 540)

    draw = ImageDraw.Draw(page)
    draw.rectangle([0, 565 * SCALE, page.width, page.height], fill=(250, 250, 248))
    line1, line2 = passport_mrz(p)
    for position, char in (mrz_edit or {}).items():
        assert line2[position] != char
        line2 = line2[:position] + char + line2[position + 1:]
    step = 20.6                                      # fixed pitch: every character gets a cell
    for y, line in ((592, line1), (642, line2)):
        for i, char in enumerate(line):
            write(draw, 47 + i * step, y, char, "mrz", 32)
    return page.resize(PASSPORT_SIZE, Image.LANCZOS)


def draw_card(p):
    """A driving licence or college ID card without any MRZ."""
    page = paper(CARD_SIZE, p["tint"], p["lines"], p["seed"])
    draw = ImageDraw.Draw(page)
    draw.rectangle([0, 0, page.width, 88 * SCALE], fill=p["accent"])
    write(draw, 40, 24, p["heading"], "bold", 30, (255, 255, 255))
    write(draw, 800, 32, "SPECIMEN", "bold", 22, (255, 255, 255))
    page.paste(portrait(p["face"], 230 * SCALE, 295 * SCALE), (40 * SCALE, 130 * SCALE))
    y = 125
    for label, value in p["rows"]:
        write(draw, 310, y, label, "sans", 16, LABEL_INK)
        write(draw, 310, y + 22, value, "bold", 25)
        y += 78
    write(draw, 40, 575, p["footer"], "sans", 15, LABEL_INK)
    specimen_mark(page, 620)
    return page.resize(CARD_SIZE, Image.LANCZOS)


# --------------------------------------------------------------------------- #
# Camera and scanner effects
# --------------------------------------------------------------------------- #
def scan(image, seed):
    """Flatbed scanner: slight softness, uneven light and sensor noise."""
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(0.45))).astype(np.float32)
    height, width = pixels.shape[:2]
    light = 1.0 - 0.05 * np.linspace(0, 1, width)[None, :] - 0.03 * np.linspace(0, 1, height)[:, None]
    pixels = pixels * light[..., None] + rng.normal(0, 2.2, (height, width, 1))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def exif(software, modified=None):
    """Camera tags like those a scanner writes. An editor replaces Software and the change time."""
    taken = "2026:11:14 10:12:30"
    tags = Image.Exif()
    tags[0x010F] = "Specimen Imaging"           # maker
    tags[0x0110] = "Flatbed S1"                 # model
    tags[0x0131] = software                     # software
    tags[0x0132] = modified or taken            # last changed
    tags.get_ifd(0x8769)[0x9003] = taken        # originally captured
    return tags.tobytes()


def jpeg(image, quality=86, software="ScanDesk 3.2", modified=None):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality, exif=exif(software, modified))
    return buffer.getvalue()


def selfie(person, seed, angle=0.0, light=1.0, warmth=0.0, turn=0.0, blink=0.0):
    """A simulated webcam picture of a synthetic person.

    `turn` imitates a small head turn: the nose is closer to the camera than the ears, so it
    travels further. That uneven movement is what the liveness check looks for.
    `blink` squeezes the eye region a little in the same way eyelids do.
    """
    face = Image.open(os.path.join(HERE, "portraits", "person_%s.png" % person)).convert("RGB")
    pixels = np.asarray(face.resize((640, 640), Image.BICUBIC))
    if turn or blink:
        yy, xx = np.mgrid[0:640, 0:640].astype(np.float32)
        depth = np.exp(-(((xx - 320) / 120) ** 2 + ((yy - 370) / 150) ** 2))
        lids = np.exp(-(((yy - 300) / 26) ** 2)) * np.exp(-(((xx - 320) / 150) ** 2))
        pixels = cv2.remap(pixels, xx - turn * depth, yy - blink * lids, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    matrix = cv2.getRotationMatrix2D((320, 320), angle, 1.06)
    pixels = cv2.warpAffine(pixels, matrix, (640, 640), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    pixels *= np.float32([1 + warmth, 1, 1 - warmth]) * light
    pixels += np.random.default_rng(seed).normal(0, 3.0, pixels.shape)
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def on_desk(card, angle, seed):
    """Photograph a card lying slightly crooked on a dark desk."""
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 26, (760, 1000)).astype(np.float32), (0, 0), 1.2)
    grain = cv2.blur(grain, (61, 1))
    desk = np.clip(np.float32([78, 60, 46]) + grain[..., None], 0, 255).astype(np.uint8)
    small = cv2.resize(np.asarray(card), (820, 517), interpolation=cv2.INTER_AREA)
    matrix = cv2.getRotationMatrix2D((410, 258), angle, 1.0)
    matrix[:, 2] += (90, 122)
    mask = cv2.warpAffine(np.full((517, 820), 255, np.uint8), matrix, (1000, 760), flags=cv2.INTER_LINEAR)
    turned = cv2.warpAffine(small, matrix, (1000, 760), flags=cv2.INTER_CUBIC)
    weight = (mask / 255.0)[..., None]
    return Image.fromarray((turned * weight + desk * (1 - weight)).astype(np.uint8))


def reopen(data):
    """What a forger starts from: the scan, decompressed in an image editor."""
    return Image.open(io.BytesIO(data)).convert("RGB")


# --------------------------------------------------------------------------- #
# The invented holders
# --------------------------------------------------------------------------- #
def passport_holder(face, surname, given, number, sex, dob, issue, expiry, place, look, seed):
    tint, lines, accent = {"blue": ((238, 243, 249), (188, 206, 229), (28, 62, 122)),
                           "green": ((240, 246, 241), (190, 216, 199), (22, 88, 66)),
                           "wine": ((248, 242, 243), (228, 200, 206), (116, 30, 52))}[look]
    return dict(face=face, surname=surname, given=given, number=number, sex=sex, dob=dob, issue=issue,
                expiry=expiry, place=place, tint=tint, lines=lines, accent=accent, seed=seed)


MIRA = passport_holder("a", "VALE", "MIRA ELISE", "UT5534821", "F", "1996-04-17", "2025-02-10",
                       "2035-02-09", "PORT ALDER", "blue", 11)
OSKAR = passport_holder("b", "LINDQUIST", "OSKAR", "UK7710362", "M", "1988-09-03", "2024-06-21",
                        "2034-06-20", "NORTHAVEN", "wine", 12)
ADA = passport_holder("c", "MARLOWE", "ADA JUNE", "UM3390475", "F", "1993-12-28", "2025-08-05",
                      "2035-08-04", "EASTMERE", "green", 13)
IRIS = passport_holder("d", "HOLLIS", "IRIS", "UH9126540", "F", "1991-07-22", "2023-03-14",
                       "2033-03-13", "PORT ALDER", "blue", 14)
JONAH = passport_holder("g", "ASHBY", "JONAH", "UA2045718", "M", "1985-01-30", "2012-05-08",
                        "2022-05-07", "NORTHAVEN", "wine", 15)
THEO = passport_holder("f", "RENWICK", "THEO", "UX8800417", "M", "1990-10-11", "2024-01-19",
                       "2034-01-18", "EASTMERE", "green", 16)

LICENCE = dict(face="h", heading="UTOPIA DRIVING LICENCE", tint=(243, 246, 240), lines=(206, 220, 196),
               accent=(38, 92, 84), seed=21, footer="Transport Authority of Utopia · Not a real document",
               rows=[("Name", "RUBEN CASTELL"), ("Licence No.", "UT07 2019 0045127"),
                     ("Date of birth", "09 AUG 1994"), ("Date of issue", "02 MAY 2023"),
                     ("Valid until", "01 MAY 2033")])
COLLEGE = dict(face="e", heading="ALDER COLLEGE OF UTOPIA", tint=(247, 244, 238), lines=(228, 216, 194),
               accent=(126, 58, 34), seed=22, footer="Student identity card · Not a real document",
               rows=[("Student name", "LEILA FENWICK"), ("Student ID No.", "ACU-2025-08163"),
                     ("Course", "MARINE ENGINEERING"), ("Date of birth", "14 NOV 2006"),
                     ("Valid until", "30 JUN 2029")])


# --------------------------------------------------------------------------- #
# The 12 cases
# --------------------------------------------------------------------------- #
def swapped_photo():
    """Paste another person's photo over a scanned passport and save the file again."""
    forged = reopen(jpeg(scan(draw_passport(IRIS), 7), quality=80))
    intruder = portrait("e", 245, 315).filter(ImageFilter.UnsharpMask(2, 90, 2))
    noise = np.random.default_rng(70).normal(0, 4.0, (315, 245, 1))
    pixels = np.clip(np.asarray(intruder) + noise, 0, 255).astype(np.uint8)
    forged.paste(Image.fromarray(pixels), (45, 110))
    return jpeg(forged, quality=95)


def edited_expiry():
    """Retouch the expiry date of a licence in an image editor, which signs the file."""
    forged = reopen(jpeg(scan(draw_card(LICENCE), 8), quality=80))
    box = (305, 455, 565, 497)
    # The forger clones clean paper over the old date, adds grain to hide it, and types a new one.
    patch = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), forged.getpixel((620, 470)))
    draw = ImageDraw.Draw(patch)
    draw.text((5, 4), "01 MAY 2039", font=ImageFont.truetype(
        os.path.join(HERE, "fonts", FONT_FILES["bold"]), 25), fill=INK)
    noise = np.random.default_rng(80).normal(0, 5.0, (patch.height, patch.width, 1))
    patch = Image.fromarray(np.clip(np.asarray(patch) + noise, 0, 255).astype(np.uint8))
    forged.paste(patch, box[:2])
    return jpeg(forged, 95, "Adobe Photoshop 25.0 (Windows)", "2026:12:02 23:41:08")


def build_cases():
    """Yield (id, mode, title, description, expected verdict, document, [selfie frames])."""
    yield ("01", "passport", "Genuine passport with selfie", "Correct MRZ, untouched scan, same person in the selfie",
           "REAL", jpeg(scan(draw_passport(MIRA), 1)), [selfie("a", 101, 3, 1.05, 0.03)])
    yield ("02", "passport", "Genuine passport, document only", "No selfie, so the face check is skipped",
           "REAL", jpeg(scan(draw_passport(OSKAR), 2)), [])
    yield ("03", "general", "Genuine driving licence, 2 frames", "Simulated webcam frames with a small head turn",
           "REAL", jpeg(scan(draw_card(LICENCE), 3)),
           [selfie("h", 103, 0, 0.98), selfie("h", 203, 1.5, 0.98, turn=16, blink=5)])
    yield ("04", "general", "Genuine college ID, tilted photo", "Lies crooked on a desk and is straightened first",
           "REAL", jpeg(scan(on_desk(draw_card(COLLEGE), 6, 40), 4), 90), [selfie("e", 104, -4, 1.04)])
    yield ("05", "passport", "Birth date edited in the MRZ", "One digit of the birth year changed",
           "FAKE", jpeg(scan(draw_passport(ADA, {14: "8"}), 5)), [])
    yield ("06", "passport", "Passport number edited", "One digit of the document number changed",
           "FAKE", jpeg(scan(draw_passport(OSKAR, {5: "7"}), 6)), [selfie("b", 106, 2)])
    yield ("07", "passport", "Pasted portrait photo", "Another face pasted over the scan. The MRZ is still correct",
           "FAKE", swapped_photo(), [])
    yield ("08", "general", "Retouched expiry date", "Expiry retyped in Photoshop to extend the licence",
           "FAKE", edited_expiry(), [])
    yield ("09", "passport", "Expired passport", "Genuine, but it ran out on 7 May 2022",
           "CHECK AGAIN", jpeg(scan(draw_passport(JONAH), 9)), [selfie("g", 109, -2, 1.02)])
    yield ("10", "passport", "Watchlisted passport", "Flawless document whose number is on the watchlist",
           "FAKE", jpeg(scan(draw_passport(THEO), 10)), [selfie("f", 110, 2)])
    yield ("11", "passport", "Blurry photo of a genuine passport", "Out of focus: must ask for a retake, not say fake",
           "CHECK AGAIN", jpeg(scan(draw_passport(MIRA).filter(ImageFilter.GaussianBlur(4.5)), 11)), [])
    yield ("12", "passport", "Wrong person in the selfie", "Genuine passport shown by somebody else",
           "FAKE", jpeg(scan(draw_passport(ADA), 12)), [selfie("d", 112, 1)])


def generate(out_dir=OUT_DIR):
    """Write all files plus manifest.json and return the manifest."""
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for number, mode, title, description, expected, document, selfies in build_cases():
        names = [number + "_document.jpg"] + ["%s_selfie_%d.jpg" % (number, i + 1) for i in range(len(selfies))]
        for name, data in zip(names, [document] + selfies):
            with open(os.path.join(out_dir, name), "wb") as handle:
                handle.write(data)
        manifest.append({"id": number, "mode": mode, "title": title, "description": description,
                         "expected": expected, "document": names[0], "selfies": names[1:]})
    # The manifest goes last: when it exists, all pictures exist too.
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return manifest


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else OUT_DIR
    print("%d specimens written to %s" % (len(generate(target)), target))
