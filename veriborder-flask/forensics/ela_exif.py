"""Stage 3: look for traces of digital editing in the pixels (ELA) and in the metadata (EXIF)."""

import base64
import io
import re
from datetime import datetime, timedelta

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import FAIL, PASS, REVIEW, detail, finding, module_result
from .quality import open_image

TITLE = "Pixel and metadata forensics"
ELA_QUALITY = 90
ELA_SIZE = 512              # longest side of the heatmap, in pixels
ELA_GAIN = 60               # amplification: real differences are only 1 to 4 brightness steps
MAX_CELLS = 125             # the heatmap keeps at most this many cells per side
MIN_AREA = 0.0015           # a suspicious patch must cover 0.15 % of the picture

# (times more error than comparable areas, and at least this many brightness steps more)
STRONG = (3.0, 0.8)
WEAK = (2.2, 0.5)

EDITORS = re.compile(
    r"photoshop|lightroom|firefly|illustrator|gimp|canva|pixelmator|affinity|paint\.net|photopea|"
    r"pixlr|snapseed|picsart|facetune|faceapp|befunky|fotor|coreldraw|inkscape|krita|"
    r"midjourney|dall.?e|stable.?diffusion", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Error Level Analysis
# --------------------------------------------------------------------------- #
def ela_cells(image):
    """Re-save the picture at Q = 90 in RAM and measure how much each 8 x 8 block changes.

    WHY IT WORKS: JPEG works in blocks of 8 x 8 pixels and rounds the detail in each block to
    multiples of fixed steps. A block that went through JPEG before already sits on such steps, so
    saving it again hardly changes it. Something pasted in later has not been rounded in the same
    way and changes more. After re-saving, the pasted area "lights up" in the difference picture.

    WHY AT ORIGINAL SIZE: shrinking a photo mixes neighbouring blocks and wipes out exactly the
    rounding we want to measure. So the comparison runs on the original pixels, and only the
    resulting map is brought to 512 px. Using brightness alone (one channel instead of three)
    keeps even a 12-megapixel photo at about 12 MB per copy.

    WHY Q = 90: it is close to what cameras and editors use. The method is weak when the forger's
    last save was also near 90, because then nothing is left to round.
    """
    if image.format == "JPEG":
        image.draft("L", image.size)            # decode the brightness channel only
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    original = np.asarray(image.convert("L"))
    rows, cols = original.shape[0] // 8, original.shape[1] // 8
    if rows < 8 or cols < 8:
        return None, None

    buffer = io.BytesIO()
    Image.fromarray(original).save(buffer, "JPEG", quality=ELA_QUALITY)
    resaved = np.asarray(Image.open(buffer))
    original, resaved = original[:rows * 8, :cols * 8], resaved[:rows * 8, :cols * 8]

    # Work through the picture in horizontal strips. The averages need decimals (4 bytes per pixel
    # instead of 1), and for a large photo that would be 180 MB if done all at once.
    error, texture = np.empty((rows, cols), np.float32), np.empty((rows, cols), np.float32)
    for top in range(0, rows, 64):
        strip = slice(top * 8, min(top + 64, rows) * 8)
        size = (cols, min(top + 64, rows) - top)
        before = original[strip]
        difference = cv2.absdiff(before, resaved[strip])
        edges = cv2.convertScaleAbs(cv2.Laplacian(before, cv2.CV_16S))
        # INTER_AREA averages, so each result cell is the mean of its 64 pixels.
        for cells, pixels in ((error, difference), (texture, edges)):
            cells[top:top + 64] = cv2.resize(pixels.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return error, texture


def find_patches(error, texture):
    """Find areas that changed far more than equally detailed areas elsewhere in the same picture.

    Text and hair always change more than plain paper, on genuine documents too. So a cell is not
    compared with the average of the picture but with the cells that hold at least as much detail.
    On an untouched scan those change about as much or more. On a forgery the pasted cells stand
    out, because even the busiest genuine text around them stays calm.
    """
    error = cv2.blur(error, (3, 3))
    texture = cv2.blur(texture, (3, 3))
    levels = np.quantile(texture, np.linspace(0, 0.97, 40))
    typical = np.array([np.percentile(error[texture >= level], 30) for level in levels])
    expected = np.interp(texture, levels, typical)
    ratio = (error + 0.1) / (expected + 0.1)

    def largest(limits):
        mask = ((ratio > limits[0]) & (error - expected > limits[1])).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            return 0.0, None
        best = max(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA])
        x, y, w, h, area = (int(v) for v in stats[best])
        return area / float(error.size), (x, y, w, h)

    return largest(STRONG), largest(WEAK), float(np.percentile(ratio, 99.5))


def draw_heatmap(error, box, orientation):
    """Colour the block errors and return a PNG as a data URL. Dark = calm, bright = changed.

    The map shows block averages instead of single pixels on purpose: printed characters would
    otherwise stay readable in it, and the heatmap would leak the document number.
    """
    rows, cols = error.shape
    shrink = min(1.0, MAX_CELLS / float(max(rows, cols)))
    small = cv2.resize(error, (max(1, int(cols * shrink)), max(1, int(rows * shrink))),
                       interpolation=cv2.INTER_AREA)
    grey = np.clip(small * ELA_GAIN, 0, 255).astype(np.uint8)
    scale = ELA_SIZE / float(max(grey.shape))
    size = (int(round(grey.shape[1] * scale)), int(round(grey.shape[0] * scale)))
    colour = cv2.applyColorMap(cv2.resize(grey, size, interpolation=cv2.INTER_LINEAR), cv2.COLORMAP_INFERNO)
    if box:
        fx, fy = size[0] / float(cols), size[1] / float(rows)
        x, y, w, h = box
        cv2.rectangle(colour, (int(x * fx) - 3, int(y * fy) - 3),
                      (int((x + w) * fx) + 3, int((y + h) * fy) + 3), (255, 255, 255), 2)
    picture = Image.fromarray(cv2.cvtColor(colour, cv2.COLOR_BGR2RGB))
    if orientation and orientation != 1:        # turn it the same way as the photo it belongs to
        tag = picture.getexif()
        tag[0x0112] = orientation
        picture = ImageOps.exif_transpose(picture)
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def _exif_time(value):
    try:
        return datetime.strptime(str(value).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def read_metadata(image, now):
    """Look for editing software and strange times. Returns (rows, findings, orientation)."""
    exif = image.getexif()
    inner = exif.get_ifd(0x8769)
    xmp = image.info.get("xmp", b"")
    xmp = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else str(xmp)
    creator = re.search(r"CreatorTool(?:>|=[\"'])([^<\"']{2,80})", xmp)
    traces = [exif.get(0x0131), exif.get(0x013B), image.info.get("Software"), image.info.get("Comment"),
              creator.group(1) if creator else None]
    traces = [str(t).strip("\x00 ")[:80] for t in traces if t]
    rows, findings = [], []

    edited = next((t for t in traces if EDITORS.search(t)), None)
    if edited:
        rows.append(detail("Software tag", "Saved by %s" % edited, REVIEW))
        findings.append(finding("EDITOR_SIGNATURE", "The file was saved by image editing software (%s)." % edited))
    elif traces:
        rows.append(detail("Software tag", "%s, not a known image editor" % traces[0]))
    elif exif:
        rows.append(detail("Software tag", "None"))
    else:
        rows.append(detail("Metadata", "None. Normal for screenshots and messaging apps, so not held against it"))

    taken, changed = _exif_time(inner.get(0x9003, "")), _exif_time(exif.get(0x0132, ""))
    # One day of slack, because cameras store local time without a time zone.
    if taken and taken > now + timedelta(days=1):
        rows.append(detail("Capture time", "Lies in the future. The camera clock may be wrong", REVIEW))
    elif taken and changed and changed > taken + timedelta(minutes=5):
        rows.append(detail("Capture time", "The file was changed after the picture was taken", REVIEW))
    elif taken:
        rows.append(detail("Capture time", "Consistent"))
    return rows, findings, exif.get(0x0112, 1)


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #
def screen_forensics(raw, now):
    """Returns (module result, heatmap data URL or None). `raw` are the original upload bytes."""
    image = open_image(raw)
    lossless = image.format == "PNG"
    rows, findings, orientation = read_metadata(image, now)
    error, texture = ela_cells(image)
    if error is None:
        rows.insert(0, detail("Error level analysis", "Picture too small", REVIEW))
        return module_result("ela_exif", TITLE, REVIEW, 0.5, "The picture is too small for pixel forensics.",
                             rows, findings), None

    (strong_area, strong_box), (weak_area, weak_box), peak = find_patches(error, texture)
    box = None
    if strong_area >= MIN_AREA:
        box = strong_box
        rows.insert(0, detail("Error level analysis", "One area (%.1f%% of the picture) changes %.0f times more than "
                              "comparable areas" % (strong_area * 100, peak), FAIL))
        findings.append(finding("ELA_TAMPER", "One area of the picture has a different compression history. It was "
                                              "probably pasted in or retouched."))
    elif weak_area >= MIN_AREA:
        box = weak_box
        rows.insert(0, detail("Error level analysis", "One area (%.1f%% of the picture) stands out slightly"
                              % (weak_area * 100), REVIEW))
        findings.append(finding("ELA_SUSPICIOUS", "One area of the picture stands out slightly in the error level "
                                                  "analysis."))
    else:
        rows.insert(0, detail("Error level analysis", "Even across the whole picture"))
    if lossless:
        rows.append(detail("File type", "PNG keeps no JPEG history, so pixel forensics is weaker here"))

    codes = {f["code"] for f in findings}
    heatmap = draw_heatmap(error, box, orientation)
    if "ELA_TAMPER" in codes:
        extra = " The file was also saved by image editing software." if "EDITOR_SIGNATURE" in codes else ""
        summary = "The white frame in the heatmap marks an area that was probably pasted in or retouched." + extra
        return module_result("ela_exif", TITLE, FAIL, 0.0, summary, rows, findings), heatmap
    if codes:
        return module_result("ela_exif", TITLE, REVIEW, 0.4, findings[0]["message"] + " This alone does not prove "
                             "fraud, but a person should look.", rows, findings), heatmap
    score = 0.85 if any(row["status"] == REVIEW for row in rows) else 1.0
    return module_result("ela_exif", TITLE, PASS, score, "No trace of editing in the pixels or the metadata.",
                         rows, findings), heatmap
