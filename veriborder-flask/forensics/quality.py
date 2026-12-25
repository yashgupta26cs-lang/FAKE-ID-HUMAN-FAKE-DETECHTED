"""Stage 1: decode in RAM, resize, straighten, and check that the photo is good enough.

A blurry photo of a genuine passport must never be called FAKE. So this stage runs first,
and a photo that fails it goes straight to CHECK AGAIN with instructions for a better photo.
"""

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import FAIL, PASS, REVIEW, detail, finding, module_result

MAX_SIDE = 1000                 # longest side of the working image, in pixels
MIN_SIDE = 480                  # a longest side below this is too small to read
MAX_JPEG_PIXELS = 36_000_000    # JPEG can be decoded at reduced size, so large photos are fine
MAX_OTHER_PIXELS = 12_000_000   # PNG and WebP must be unpacked whole: 12 MP = 36 MB of RAM
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")

BLUR_FAIL = 60.0                # Laplacian variance below this: text edges are gone
BLUR_WARN = 130.0               # between the two limits: usable, but soft
GLARE_FAIL = 0.045              # share of the picture that is burnt out by a reflection
GLARE_WARN = 0.012

TITLE = "Image quality"


class ImageError(ValueError):
    """The upload is not an image this app can read. The message is shown to the user."""


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def open_image(raw):
    """Open image bytes from RAM and check format and size before unpacking any pixels.

    Reading only the header first matters: a tiny file can claim to be 50,000 x 50,000 pixels
    ("decompression bomb") and would use up the server's 512 MB if it were unpacked.
    """
    if not raw:
        raise ImageError("The file is empty.")
    try:
        image = Image.open(io.BytesIO(raw), formats=ALLOWED_FORMATS)
    except Image.DecompressionBombError:
        raise ImageError("The image has too many pixels. The limit is 36 megapixels for JPEG and 12 for PNG and WebP.") from None
    except Exception:
        raise ImageError("This file is not a readable JPEG, PNG or WebP image.") from None
    limit = MAX_JPEG_PIXELS if image.format == "JPEG" else MAX_OTHER_PIXELS
    if image.width * image.height > limit:
        raise ImageError("The image has too many pixels. The limit is 36 megapixels for JPEG and 12 for PNG and WebP.")
    return image


def decode_upload(raw):
    """Turn uploaded bytes into an upright BGR image of at most 1000 px, without touching disk."""
    image = open_image(raw)
    native = (image.width, image.height)
    try:
        # For JPEG, draft() lets the decoder skip detail while unpacking: a 12 MP phone photo
        # comes out at 1/2 or 1/4 size straight away and never needs its full 36 MB.
        image.draft("RGB", (MAX_SIDE, MAX_SIDE))
        # Phones store "this picture is sideways" as a tag instead of turning the pixels.
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "P"):
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        image = image.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        rgb = np.asarray(image, dtype=np.uint8)
    except Exception:
        raise ImageError("The image file is damaged and cannot be decoded.") from None
    # Pillow stores colours as red-green-blue, OpenCV expects blue-green-red.
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), native


# --------------------------------------------------------------------------- #
# Straightening
# --------------------------------------------------------------------------- #
def _find_card(gray):
    """Look for the four corners of a card lying on a contrasting background."""
    height, width = gray.shape
    scale = 500.0 / max(height, width)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    # Otsu's method picks the brightness that best separates two groups of pixels, here
    # "card" and "table". Try both cases: light card on dark table, and the reverse.
    for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, mask = cv2.threshold(small, 0, 255, mode + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = cv2.convexHull(max(contours, key=cv2.contourArea))
        area = cv2.contourArea(contour)
        share = area / float(small.size)
        if not 0.20 < share < 0.93:
            continue
        corners = cv2.approxPolyDP(contour, 0.03 * cv2.arcLength(contour, True), True)
        (_, (box_w, box_h), _) = cv2.minAreaRect(contour)
        if len(corners) != 4 or box_w * box_h <= 0 or area / (box_w * box_h) < 0.85:
            continue
        ratio = max(box_w, box_h) / max(1.0, min(box_w, box_h))
        if 1.2 < ratio < 1.8:       # ID cards are 1.59 : 1 and passport pages 1.42 : 1
            return corners.reshape(4, 2).astype(np.float32) / scale
    return None


def _order_corners(points):
    """Return corners as top-left, top-right, bottom-right, bottom-left.

    x + y is smallest at the top-left and largest at the bottom-right; y - x is smallest at the
    top-right and largest at the bottom-left.
    """
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.float32([points[total.argmin()], points[diff.argmin()],
                       points[total.argmax()], points[diff.argmax()]])


def _line_tilt(gray):
    """Median angle of the long straight lines in the picture, in degrees."""
    edges = cv2.Canny(gray, 60, 180)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=120,
                            minLineLength=int(gray.shape[1] * 0.35), maxLineGap=12)
    if lines is None:
        return 0.0
    angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in lines.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) < 20]
    return float(np.median(angles)) if len(angles) >= 3 else 0.0


def deskew(bgr):
    """Straighten a tilted card. Returns (image, description of what was done)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners = _find_card(gray)
    if corners is not None:
        tl, tr, br, bl = _order_corners(corners)
        card_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        card_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        if card_w > card_h:
            # A perspective transform maps the four corners onto a clean rectangle, which
            # removes both the tilt and the camera angle in one step.
            grow = min(MAX_SIDE / card_w, 1.4)
            out_w, out_h = int(card_w * grow), int(card_h * grow)
            target = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
            matrix = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), target)
            angle = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
            flat = cv2.warpPerspective(bgr, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC)
            return flat, "Card found and straightened (tilt %.1f°)" % abs(angle)
    angle = _line_tilt(gray)
    if abs(angle) >= 0.7:
        height, width = gray.shape
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        turned = cv2.warpAffine(bgr, matrix, (width, height), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
        return turned, "Straightened by %.1f°" % abs(angle)
    return bgr, "Already straight"


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def laplacian_variance(gray):
    """Sharpness score of a greyscale image.

    WHY IT WORKS: the Laplacian is the second derivative of brightness. It is near zero where
    brightness changes slowly and strongly positive or negative at a crisp edge, such as the
    border of a printed letter. A sharp photo therefore has Laplacian values that are spread far
    apart (high variance). Blur turns every edge into a gentle ramp, the values bunch up around
    zero, and the variance collapses.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def glare_ratio(bgr):
    """Share of the picture covered by burnt-out, colourless blobs.

    WHY IT WORKS: a flash reflection pushes the sensor to its maximum, so those pixels are almost
    255 in all three channels and every printed detail in them is lost. White paper is bright too,
    but it still carries text and texture, so only large blobs that are completely flat count.
    """
    darkest_channel = bgr.min(axis=2)
    burnt = (darkest_channel >= 250).astype(np.uint8)
    if burnt.mean() > 0.5:          # a digital ID on a pure white page, not a reflection
        return 0.0
    # Opening removes anything thinner than the kernel, such as gaps between letters.
    burnt = cv2.morphologyEx(burnt, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(burnt)
    smallest = 0.004 * burnt.size
    total = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)
                if stats[i, cv2.CC_STAT_AREA] >= smallest)
    return total / float(burnt.size)


def check_quality(bgr, native_size, deskew_note=""):
    """Judge a document photo. Status REVIEW with a QUALITY_RETAKE finding stops the pipeline."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = laplacian_variance(gray)
    glare = glare_ratio(bgr)
    longest = max(native_size)

    advice = []
    if longest < MIN_SIDE:
        advice.append("Move closer or use a higher resolution, so the card fills the frame.")
    if sharpness < BLUR_FAIL:
        advice.append("Hold the phone steady, tap the card to focus, and use brighter light.")
    if glare > GLARE_FAIL:
        advice.append("Turn off the flash and tilt the card slightly until the bright spot is gone.")

    def grade(bad, soft):
        return FAIL if bad else REVIEW if soft else PASS

    details = [
        detail("Sharpness (Laplacian variance)", "%.0f, needs at least %.0f" % (sharpness, BLUR_FAIL),
               grade(sharpness < BLUR_FAIL, sharpness < BLUR_WARN)),
        detail("Glare", "%.1f%% of the picture, limit %.1f%%" % (glare * 100, GLARE_FAIL * 100),
               grade(glare > GLARE_FAIL, glare > GLARE_WARN)),
        detail("Original size", "%d × %d pixels" % native_size, grade(longest < MIN_SIDE, False)),
        detail("Alignment", deskew_note or "Not checked"),
    ]
    if advice:
        for row in details:             # a bad photo is a reason to retake, not proof of fraud
            if row["status"] == FAIL:
                row["status"] = REVIEW
        result = module_result(
            "quality", TITLE, REVIEW, 0.2,
            "The photo is not clear enough to judge the document fairly. Please take it again.",
            details, [finding("QUALITY_RETAKE", "The photo is too unclear to judge the document.")])
        result["advice"] = advice
        return result

    soft = sharpness < BLUR_WARN or glare > GLARE_WARN
    result = module_result(
        "quality", TITLE, PASS, 0.75 if soft else 1.0,
        "The photo is usable, but slightly soft or shiny." if soft
        else "The photo is sharp and free of glare.", details)
    result["advice"] = []
    return result
