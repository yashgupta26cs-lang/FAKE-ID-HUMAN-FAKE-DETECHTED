"""
VeriBorder AI - 4-Layer Forensic & Biometric Screening Pipeline
================================================================

Layer 1  perform_ela_forensics     Error Level Analysis (JPEG re-compression forensics)
Layer 2  extract_and_verify_mrz    Tesseract OCR + ICAO 9303 TD3 check-digit verification
Layer 3  verify_biometric_face     Haar face detection + 128-D LBP/structural signature
Layer 4  compute_risk_verdict      Trust score, itemised flags and final verdict

Design constraints: no deep-learning runtimes. Everything here is deterministic
classical computer vision built on OpenCV (headless), NumPy, Pillow, pytesseract
and the ``mrz`` package so the service fits comfortably in a 512 MB container.

Important limitations (this is a demo screening aid, not a certified system):
  * An MRZ check digit only proves the MRZ characters are internally
    consistent. A forger who recomputes the digits passes this layer; real
    systems also verify the chip (ePassport PKI) and physical security features.
  * ELA is reliable on single-generation digital JPEGs. Camera photos of a
    physical document carry sensor noise and re-compression that weaken it.
  * The LBP biometric signature is a lightweight texture/geometry descriptor,
    not a trained face-recognition embedding. It is suitable for demos and
    controlled captures, not for unattended high-assurance decisions.
"""

from __future__ import annotations

import io
import os
import re
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from mrz.checker.td3 import TD3CodeChecker
from mrz.checker.mrva import MRVACodeChecker
from PIL import Image, ImageOps, JpegImagePlugin

import mrz_reader
import page_checks

# --------------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------------- #
cv2.setNumThreads(2)

ELA_QUALITY = 90
ELA_BLOCK = 16
ELA_MAX_PIXELS = 4_200_000           # scans up to this size are analysed on their native JPEG grid
ELA_REDUCED_SIDE = 1000              # larger phone photos: analysed on a reduced copy (speed + memory)
ELA_PREVIEW_SIDE = 640               # the heatmap shown in the UI / PDF is rendered at this size
ELA_MIN_CLUSTER_BLOCKS = 12          # connected anomalous blocks needed to call tampering
ELA_TAMPER_PERCENT = 0.5             # % of textured blocks that must be anomalous
ELA_ABS_FLOOR = 0.30                 # minimum mean block error (0-255 scale) to be an outlier
ELA_GRADIENT_BINS = 8                # edge-density bins used for the per-bin robust baseline
ELA_Z_THRESHOLD = 4.0                # robust z-score (median/MAD) needed to mark a block anomalous
ELA_CRITICAL_CLUSTER_BLOCKS = 24     # a single splice this large (>= 6144 px^2) is treated as forgery

# "camera" profile, used for General Photo ID mode: a phone photo of a laminated card carries
# sensor noise, double JPEG compression from the phone and specular glare from the laminate.
# Those raise the error of whole areas of a genuine card, so the profile demands stronger and
# larger outliers and ignores blocks that are blown out by glare.
ELA_PROFILES = {
    "document": {"z": ELA_Z_THRESHOLD, "min_cluster": ELA_MIN_CLUSTER_BLOCKS,
                 "critical_cluster": ELA_CRITICAL_CLUSTER_BLOCKS, "tamper_percent": ELA_TAMPER_PERCENT,
                 "abs_floor": ELA_ABS_FLOOR, "glare_mask": True},
    "camera": {"z": 6.0, "min_cluster": 20, "critical_cluster": 60, "tamper_percent": 1.0,
               "abs_floor": 0.6, "glare_mask": True},
}

# Primary biometric engine: OpenCV DNN (YuNet face detector + SFace 128-D face embedding,
# both ONNX models run by cv2.dnn - no TensorFlow / PyTorch). Thresholds are cosine similarity
# of L2-normalised SFace embeddings (OpenCV's published same-person threshold is 0.363).
_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SFACE_MODEL = os.path.join(_MODEL_DIR, "face_recognition_sface_2021dec.onnx")
YUNET_MODEL = os.path.join(_MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MATCH_THRESHOLD = 0.50         # >= : same person (auto-clear)
SFACE_REVIEW_THRESHOLD = 0.363       # between review and match -> manual review; below -> mismatch

# Fallback engine (models missing): Haar cascade + LBP/structure descriptor
FACE_MATCH_THRESHOLD = 0.86          # cosine similarity required for ID <-> selfie match
FACE_REVIEW_THRESHOLD = 0.78         # between review and match -> manual review
FACE_DESCRIPTOR_SIZE = 96
LBP_WEIGHT = 0.15                    # share of cosine similarity carried by LBP texture (rest: structure)

TESSERACT_MRZ_CONFIG = (
    "--oem 1 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
)
TESSERACT_TEXT_CONFIG = "--oem 1 --psm 6"

_CASCADE_DIR = cv2.data.haarcascades
_FACE_CASCADES: List[cv2.CascadeClassifier] = []
for _name in (
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_frontalface_alt.xml",
):
    _path = os.path.join(_CASCADE_DIR, _name)
    if os.path.exists(_path):
        _clf = cv2.CascadeClassifier(_path)
        if not _clf.empty():
            _FACE_CASCADES.append(_clf)

_YUNET = None
_YUNET_GHOST = None            # own copy for the ghost-portrait search, which changes its settings
_SFACE = None
try:
    if os.path.isfile(SFACE_MODEL) and os.path.isfile(YUNET_MODEL):
        _YUNET = cv2.FaceDetectorYN.create(YUNET_MODEL, "", (320, 320), 0.6, 0.3, 5000)
        _YUNET_GHOST = cv2.FaceDetectorYN.create(YUNET_MODEL, "", (320, 320), 0.6, 0.3, 5000)
        _SFACE = cv2.FaceRecognizerSF.create(SFACE_MODEL, "")
except (cv2.error, AttributeError) as _exc:  # older OpenCV or unreadable model -> Haar/LBP fallback
    _YUNET = _SFACE = None

_EYE_CASCADE: Optional[cv2.CascadeClassifier] = None
_eye_path = os.path.join(_CASCADE_DIR, "haarcascade_eye.xml")
if os.path.exists(_eye_path):
    _EYE_CASCADE = cv2.CascadeClassifier(_eye_path)
    if _EYE_CASCADE.empty():
        _EYE_CASCADE = None


def _utcnow() -> datetime:
    """Naive UTC 'now' (same value as datetime.utcnow(), without its 3.12 deprecation warning)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# Every layer except ELA / EXIF works on a copy whose longest side is at most this many
# pixels. A 12 MP phone photo shrinks ~12x in pixel count, which is what keeps a full
# screening near 1.5-2 s, while 1000 px still leaves crisp edges for OCR (the MRZ band is
# upscaled again for Tesseract) and a portrait of 150+ px for the face model.
MAX_WORK_SIDE = 1000

ImageSource = Any   # file path, raw upload bytes, a file-like object or an already decoded BGR array


def _as_file(src: ImageSource) -> Any:
    """Something Image.open() accepts: raw bytes are wrapped in a BytesIO (in-memory scans)."""
    if isinstance(src, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(src))
    if hasattr(src, "seek"):
        src.seek(0)
    return src


def downscale_long_side(bgr: np.ndarray, long_side: int = MAX_WORK_SIDE) -> np.ndarray:
    """Shrink proportionally (INTER_AREA) so max(h, w) == long_side; smaller images are untouched."""
    h, w = bgr.shape[:2]
    if max(h, w) <= long_side:
        return bgr
    s = long_side / float(max(h, w))
    return cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def decode_image(src: ImageSource, long_side: int = MAX_WORK_SIDE) -> np.ndarray:
    """
    Decode an upload to BGR uint8 and immediately downscale it so its longest side is at
    most ``long_side`` px. Raw bytes go through cv2.imdecode; the EXIF orientation of phone
    photos is honoured. Large JPEGs are first reduced inside the decoder (DCT scaling),
    which avoids materialising all 12+ MP of a phone photo.
    """
    if isinstance(src, np.ndarray):
        return downscale_long_side(src, long_side)
    with Image.open(_as_file(src)) as im:
        orientation = 1
        try:
            orientation = int(im.getexif().get(0x0112, 1) or 1)
        except Exception:  # noqa: BLE001
            orientation = 1
        if (im.format or "").upper() in ("JPEG", "MPO") and orientation == 1 and isinstance(
                src, (bytes, bytearray, memoryview)):
            bgr = cv2.imdecode(np.frombuffer(bytes(src), np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                return downscale_long_side(bgr, long_side)
        if (im.format or "").upper() == "JPEG":
            im.draft("RGB", (long_side * 2, long_side * 2))   # DCT-domain 1/2..1/8 reduction, never below 2x target
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB"))
    return downscale_long_side(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), long_side)


def _load_bgr(image_path: ImageSource) -> np.ndarray:
    """Load an image as BGR uint8 (EXIF orientation honoured), downscaled to MAX_WORK_SIDE."""
    return decode_image(image_path)


# =========================================================================== #
# PRE-PROCESSING - AUTO-CROP + PERSPECTIVE STRAIGHTENING
# =========================================================================== #
ALIGN_MIN_AREA = 0.12        # document must cover at least 12% of the photo
ALIGN_MAX_AREA = 0.92        # above this the document already fills the frame: keep the original
ALIGN_WORK_SIDE = 1000       # contour search runs on a downscaled copy
ALIGN_SOURCE_SIDE = 2000     # the perspective warp samples this copy (then capped at MAX_WORK_SIDE)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _on_border(quad: np.ndarray, shape: Tuple[int, ...]) -> bool:
    """True when two or more corners lie on the edge of the picture and the outline still leaves a
    good part of the picture out, i.e. a shadow boundary cuts through a page that fills the frame."""
    h, w = shape[:2]
    pts = quad.reshape(4, 2)
    m = 0.015 * max(h, w)
    touching = sum(bool(x < m or y < m or x > w - 1 - m or y > h - 1 - m) for x, y in pts)
    return touching >= 2 and cv2.contourArea(pts.astype(np.float32)) < 0.97 * h * w


def _find_document_quad(bgr: np.ndarray) -> Tuple[Optional[np.ndarray], float, str]:
    """Largest convex 4-corner outline in the photo. Returns (quad, area ratio, note).
    note is 'fills-frame' when only the image border itself was found and 'multiple'
    when two separate documents of similar size lie on the page (e.g. both sides of
    an ID card on one scan): cropping to one would lose the other."""
    h, w = bgr.shape[:2]
    scale = ALIGN_WORK_SIDE / float(max(h, w))
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    frame_area = float(small.shape[0] * small.shape[1])
    # Two edge maps: Canny catches printed card edges, Otsu catches a pale page on a dark desk
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.dilate(cv2.Canny(gray, 40, 130), np.ones((3, 3), np.uint8), iterations=2)
    found: List[Tuple[float, np.ndarray, str, Tuple[float, float]]] = []
    shadow = 0.0
    for name, mask in (("canny", edges), ("otsu", otsu)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            area = cv2.contourArea(c)
            ratio = area / frame_area
            if ratio < ALIGN_MIN_AREA:
                break
            peri = cv2.arcLength(c, True)
            quad = None
            for eps in (0.015, 0.025, 0.04):
                approx = cv2.approxPolyDP(c, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx
                    break
            if quad is not None and name == "otsu" and _on_border(quad, small.shape):
                shadow = max(shadow, ratio)   # bright part of an unevenly lit scan, not a document edge
                continue
            if quad is None:
                rect = cv2.minAreaRect(c)
                box_area = rect[1][0] * rect[1][1]
                if box_area <= 0 or area / box_area < 0.88:     # not rectangular enough
                    continue
                quad = cv2.boxPoints(rect).reshape(4, 1, 2)
                if name == "otsu" and _on_border(quad, small.shape):
                    shadow = max(shadow, ratio)
                    continue
            m = cv2.moments(c)
            centre = (m["m10"] / max(m["m00"], 1e-6), m["m01"] / max(m["m00"], 1e-6))
            found.append((ratio, quad.astype(np.float32) / scale, name, centre))
    if shadow > max([f[0] for f in found if f[0] <= 0.97], default=0.0):
        return np.float32([[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]]), 1.0, "fills-frame"
    if not found:
        return None, 0.0, "none"
    inner = [f for f in found if f[0] <= 0.97]
    if not inner:
        return max(found, key=lambda f: f[0])[1], max(f[0] for f in found), "fills-frame"
    best = max(inner, key=lambda f: f[0])
    diag = float(np.hypot(*small.shape[:2]))
    for other in inner:
        if other is best or other[0] < best[0] * 0.5:
            continue
        if np.hypot(other[3][0] - best[3][0], other[3][1] - best[3][1]) > 0.2 * diag:
            return best[1], best[0], "multiple"
    return best[1], best[0], best[2]


def auto_align_document(image_path: ImageSource, output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Detect the document's outer boundary in a photo (e.g. a passport lying on a desk,
    shot at an angle with a phone), then crop and perspective-warp it to a flat,
    straight rectangle. A scan or photo where the document already fills the frame
    is left untouched. Returns what was done; ``image`` holds the (downscaled) BGR
    array that OCR / MRZ / face matching read, and it is also written to output_path
    when one is given (Privacy Shield scans pass none and stay in RAM). ELA and EXIF always use the original
    upload, because warping would erase the compression and metadata evidence.
    """
    # The boundary is searched on a 1000 px copy, but the warp samples a 2000 px copy so a card
    # that covers only part of a phone photo still keeps enough pixels for OCR. The result is
    # capped at MAX_WORK_SIDE again.
    bgr = decode_image(image_path, ALIGN_SOURCE_SIDE)
    h, w = bgr.shape[:2]
    work = downscale_long_side(bgr, MAX_WORK_SIDE)
    info: Dict[str, Any] = {"applied": False, "reason": "", "coverage": None, "corners": None,
                            "skew_degrees": None, "output_size": [work.shape[1], work.shape[0]],
                            "path": image_path if isinstance(image_path, str) else None, "image": work,
                            "image_full": bgr}
    quad, ratio, method = _find_document_quad(bgr)
    info["coverage"] = round(ratio, 3) if quad is not None else None
    if quad is None:
        info["reason"] = "no document boundary found; original image used"
        return info
    if method == "multiple":
        info["reason"] = "several documents on the page (e.g. both sides of a card); original image used"
        return info
    if method == "fills-frame" or ratio > ALIGN_MAX_AREA:
        info["reason"] = "document already fills the frame; original image used"
        return info
    tl, tr, br, bl = _order_corners(quad)
    out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if out_w < 300 or out_h < 200:
        info["reason"] = "detected boundary too small; original image used"
        return info
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    warped = cv2.warpPerspective(bgr, matrix, (out_w, out_h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    info["image_full"] = warped          # MRZ, printed dates and ghost portrait need the fine detail
    warped = downscale_long_side(warped, MAX_WORK_SIDE)
    out_h, out_w = warped.shape[:2]
    skew = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
    if output_path:
        cv2.imwrite(output_path, warped, [cv2.IMWRITE_JPEG_QUALITY, 95])
    info.update({"applied": True, "image": warped, "reason": f"document boundary found ({method}); cropped and straightened",
                 "corners": [[int(x), int(y)] for x, y in (tl, tr, br, bl)], "skew_degrees": round(skew, 1),
                 "output_size": [out_w, out_h], "path": output_path or None})
    return info


# =========================================================================== #
# LAYER 0 - IMAGE QUALITY PRE-CHECK
# =========================================================================== #
# Calibrated on the specimen scans and selfies (see README):
#   document page at 1000 px long side: sharp scans 1000-1500, Gaussian blur sigma 2 ~110, sigma 3 ~30
#   face crop at 256 px: sharp selfies 85-190, blur sigma ~1 px 28-60, sigma ~2 px 7-14
QUALITY_DOC_BLUR_MIN = 60.0          # Laplacian variance of the page below this = too blurry to read
QUALITY_FACE_BLUR_MIN = 12.0         # Laplacian variance of the face crop below this = too blurry to match
QUALITY_WHOLE_BLUR_MIN = 4.0         # selfie with no detectable face: whole frame at 1000 px
QUALITY_DOC_MOTION_MIN = 15.0        # weakest directional 2nd derivative variance (sharp pages 370+, 12 px smear ~15)
QUALITY_DARK_MAX = 45.0              # mean grey level below this = too dark
QUALITY_FACE_DARK_MAX = 32.0         # same for a selfie, measured on the face itself: hair, skin tone and a
                                     # dark room must not fail a face the matcher can still read
QUALITY_BRIGHT_MIN = 235.0           # mean grey level above this = overexposed / glare


def _resize_long_side(gray: np.ndarray, long_side: int) -> np.ndarray:
    h, w = gray.shape[:2]
    scale = long_side / float(max(h, w))
    if abs(scale - 1.0) < 1e-3:
        return gray
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=interp)


def check_image_quality(image_path: str, kind: str = "document") -> Dict[str, Any]:
    """
    Fast blur / lighting gate run before the forensic layers.

    Blur: variance of the Laplacian (sharp edges -> high variance). The image is first
    rescaled to a fixed size so the figure does not depend on the upload resolution. For
    a face photo the measurement is taken on the detected face only, because a soft or
    plain background would otherwise make every webcam selfie look blurry.
    Lighting: mean grey level of the whole image (< 45 too dark, > 235 overexposed).
    """
    bgr = _load_bgr(image_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness, dark_max = float(gray.mean()), QUALITY_DARK_MAX
    region = "page"
    if kind == "face":
        box = None
        if _YUNET is not None:
            try:
                h, w = bgr.shape[:2]
                scale = min(1.0, 1280.0 / max(h, w))
                small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
                _YUNET.setInputSize((small.shape[1], small.shape[0]))
                _, faces = _YUNET.detect(small)
                if faces is not None and len(faces):
                    f = max(faces, key=lambda r: r[2] * r[3])
                    x, y, fw, fh = [int(v / scale) for v in f[:4]]
                    x, y = max(0, x), max(0, y)
                    if fw > 16 and fh > 16:
                        box = (x, y, fw, fh)
            except Exception:  # noqa: BLE001 - quality gate must never break a scan
                box = None
        if box is not None:
            x, y, fw, fh = box
            sharp_src = _resize_long_side(gray[y:y + fh, x:x + fw], 256)
            brightness, dark_max = float(gray[y:y + fh, x:x + fw].mean()), QUALITY_FACE_DARK_MAX
            blur_min, region = QUALITY_FACE_BLUR_MIN, "face"
        else:
            sharp_src = _resize_long_side(gray, 1000)
            blur_min, region = QUALITY_WHOLE_BLUR_MIN, "frame"
    else:
        sharp_src = _resize_long_side(gray, 1000)
        blur_min = QUALITY_DOC_BLUR_MIN
    sharpness = float(cv2.Laplacian(sharp_src, cv2.CV_64F).var())
    # Motion blur smears edges in one direction only, which the Laplacian (sum of both
    # directions) can miss: check the weaker of the x and y second derivatives as well.
    directional = None
    if kind != "face":
        directional = float(min(cv2.Sobel(sharp_src, cv2.CV_64F, 2, 0, ksize=1).var(),
                                cv2.Sobel(sharp_src, cv2.CV_64F, 0, 2, ksize=1).var()))

    too_dark = brightness < dark_max
    too_bright = brightness > QUALITY_BRIGHT_MIN
    motion = directional is not None and directional < QUALITY_DOC_MOTION_MIN
    # A dim photo has low contrast, which also lowers the edge variance; report the
    # lighting problem alone in that case rather than calling it blurry.
    too_blurry = (sharpness < blur_min or motion) and not too_dark
    problems = []
    if too_blurry:
        problems.append("motion-blurred" if motion and sharpness >= blur_min else "too blurry")
    if too_dark:
        problems.append("too dark")
    if too_bright:
        problems.append("overexposed (glare)")
    return {
        "kind": kind,
        "ok": not problems,
        "too_blurry": too_blurry,
        "poor_lighting": too_dark or too_bright,
        "too_dark": too_dark,
        "too_bright": too_bright,
        "problems": problems,
        "sharpness": round(sharpness, 1),
        "sharpness_min": blur_min,
        "sharpness_region": region,
        "directional_sharpness": round(directional, 1) if directional is not None else None,
        "brightness": round(brightness, 1),
        "brightness_range": [dark_max, QUALITY_BRIGHT_MIN],
    }


# =========================================================================== #
# LAYER 1 - ERROR LEVEL ANALYSIS
# =========================================================================== #
def perform_ela_forensics(image_path: ImageSource, output_ela_path: Optional[str] = None,
                          profile: str = "document") -> Dict[str, Any]:
    """
    Error Level Analysis.

    The document is re-saved at 90% JPEG quality and compared pixel-by-pixel
    with the upload. Regions that already went through the same compression
    history change very little; regions pasted in from another source (a
    different portrait, retyped DOB digits, a forged stamp) carry a different
    compression history and light up.

    Splicing detection compares each 16x16 block's compression error,
    normalised by its own edge energy (so ordinary text edges do not trigger),
    against a robust global baseline (median + MAD). Connected clusters of
    outlier blocks are reported as tampered regions.

    ELA needs the upload's own 8x8 JPEG grid, so it reads the original bytes (not the
    1000 px working copy). The heatmap is rendered at ELA_PREVIEW_SIDE and returned as
    JPEG bytes (``heatmap_jpeg``); it is also written to output_ela_path when given.
    """
    cfg = ELA_PROFILES.get(profile, ELA_PROFILES["document"])
    drafted = False
    with Image.open(_as_file(image_path)) as im:
        source_format = (im.format or "").upper()
        subsampling = -1
        if source_format == "JPEG":
            try:
                subsampling = int(JpegImagePlugin.get_sampling(im))
            except Exception:  # noqa: BLE001 - exotic JPEG variants
                subsampling = -1
        drafted = source_format == "JPEG" and im.size[0] * im.size[1] > ELA_MAX_PIXELS
        if drafted:
            im.draft("RGB", (ELA_REDUCED_SIDE, ELA_REDUCED_SIDE))     # fast DCT-domain reduction of phone photos
        if int(im.getexif().get(0x0112, 1) or 1) != 1:
            im = ImageOps.exif_transpose(im)
        original = im.convert("RGB")
    # Re-save with the SAME chroma subsampling as the upload so that colour edges
    # do not produce false error; unknown -> 4:2:0 (camera/web default).
    if subsampling not in (0, 1, 2):
        subsampling = 2

    downscaled = drafted
    w, h = original.size
    if w * h > ELA_MAX_PIXELS or (drafted and max(w, h) > ELA_REDUCED_SIDE):
        # A resample destroys the camera's own block grid anyway, so a large phone photo is
        # analysed on a reduced copy (re-saved once at q90 below) to keep this layer fast.
        factor = ELA_REDUCED_SIDE / float(max(w, h))
        original = original.resize((int(w * factor), int(h * factor)), Image.BILINEAR, reducing_gap=2.0)
        downscaled = True
        w, h = original.size

    buf = io.BytesIO()
    original.save(buf, "JPEG", quality=ELA_QUALITY, subsampling=subsampling)
    buf.seek(0)
    orig_rgb = np.asarray(original, dtype=np.uint8)
    del original
    with Image.open(buf) as rs:
        res_rgb = np.asarray(rs.convert("RGB"), dtype=np.uint8)
    buf.close()

    # Pixel-wise LUMA error. Chroma is stored at reduced resolution (4:2:0), so saturated
    # colour edges (header bands, red ink) carry large chroma error on every genuine
    # scan; splices show up in luma, where the full-resolution signal lives.
    gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(gray, cv2.cvtColor(res_rgb, cv2.COLOR_RGB2GRAY))   # H x W uint8
    del res_rgb, orig_rgb

    # ---------------- Heatmap rendering (preview size) ----------------
    max_diff = float(diff.max()) if diff.size else 0.0
    hist = np.bincount(diff.ravel(), minlength=256)
    cdf = np.cumsum(hist) / float(max(diff.size, 1))
    p995 = float(np.searchsorted(cdf, 0.995))
    amp_gain = 255.0 / max(p995, 1.0)
    pv_scale = min(1.0, ELA_PREVIEW_SIDE / float(max(w, h)))
    pv_size = (max(1, int(round(w * pv_scale))), max(1, int(round(h * pv_scale))))
    # max-pool style shrink (dilate first) so thin hot edges stay visible in the small preview
    k = max(1, int(round(1.0 / pv_scale)))
    diff_pv = cv2.resize(cv2.dilate(diff, np.ones((k, k), np.uint8)) if k > 1 else diff, pv_size,
                         interpolation=cv2.INTER_AREA)
    amplified = cv2.convertScaleAbs(diff_pv, alpha=amp_gain)       # normalise + amplify
    amplified = cv2.GaussianBlur(amplified, (3, 3), 0)
    heat = cv2.applyColorMap(amplified, cv2.COLORMAP_JET)
    gray_pv = cv2.resize(gray, pv_size, interpolation=cv2.INTER_AREA)
    overlay = cv2.addWeighted(cv2.cvtColor(gray_pv, cv2.COLOR_GRAY2BGR), 0.35, heat, 0.75, 0)
    del heat, amplified, diff_pv, gray_pv
    glare = None
    if cfg["glare_mask"]:
        glare = (gray >= 248).astype(np.float32)                 # specular glare on a laminate

    # ---------------- Block statistics ----------------
    gx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3), alpha=0.5)
    gy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3), alpha=0.5)
    grad = cv2.add(gx, gy)                                         # |gx|+|gy| (scaled, uint8)
    del gx, gy, gray

    bh, bw = h // ELA_BLOCK, w // ELA_BLOCK
    anomaly_mask = np.zeros((max(bh, 1), max(bw, 1)), dtype=np.uint8)
    anomaly_percent = 0.0
    regions: List[Dict[str, int]] = []
    tampered = False
    global_mean_error = float(diff.mean()) if diff.size else 0.0
    baseline = 0.0
    largest_cluster = 0
    peak_ratio = 0.0
    median_block_error = 0.0
    kept_largest = 0

    if bh >= 4 and bw >= 4:
        hc, wc = bh * ELA_BLOCK, bw * ELA_BLOCK
        e_blocks = cv2.resize(diff[:hc, :wc].astype(np.float32), (bw, bh), interpolation=cv2.INTER_AREA)
        g_blocks = cv2.resize(grad[:hc, :wc].astype(np.float32), (bw, bh), interpolation=cv2.INTER_AREA) * 2.0

        # Compression energy is compared only against blocks of similar edge
        # density: textured blocks are split into gradient-quantile bins, and each
        # block gets a robust z-score (median / MAD) inside its own bin. Dense
        # genuine text and printed MRZ glyphs stay inside their bin's spread; a
        # spliced patch saved at a different JPEG quality sits far outside it.
        textured = g_blocks > 4.0
        if glare is not None:
            glare_blocks = cv2.resize(glare[:hc, :wc], (bw, bh), interpolation=cv2.INTER_AREA)
            textured &= glare_blocks < 0.05
        if textured.sum() < 16:
            textured = np.ones_like(textured, dtype=bool)
        e_vals = e_blocks[textured]
        baseline = float(np.median(e_vals))
        g_tex = g_blocks[textured]
        edges = np.quantile(g_tex, np.linspace(0.0, 1.0, ELA_GRADIENT_BINS + 1))
        bin_idx = np.clip(np.searchsorted(edges, g_blocks, side="right") - 1, 0, ELA_GRADIENT_BINS - 1)
        zscore = np.zeros_like(e_blocks, dtype=np.float32)
        for k in range(ELA_GRADIENT_BINS):
            sel = textured & (bin_idx == k)
            if int(sel.sum()) < 8:
                continue
            vals = e_blocks[sel]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            zscore[sel] = (vals - med) / (mad + 0.05)
        outlier = (zscore > cfg["z"]) & (e_blocks > cfg["abs_floor"]) & textured
        anomaly_mask = outlier.astype(np.uint8)

        # Keep only connected clusters (isolated blocks are compression noise)
        kernel = np.ones((3, 3), np.uint8)
        closed = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, kernel)
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        kept = np.zeros_like(anomaly_mask)
        for lab in range(1, n_lab):
            members = (labels == lab) & (anomaly_mask == 1)
            count = int(members.sum())
            largest_cluster = max(largest_cluster, count)
            cluster_energy = float(e_blocks[members].mean()) if count else 0.0
            if count >= cfg["min_cluster"]:
                kept[members] = 1
                kept_largest = max(kept_largest, count)
                x, y, bwid, bhei = stats[lab, :4]
                regions.append({
                    "x": int(x * ELA_BLOCK), "y": int(y * ELA_BLOCK),
                    "w": int(bwid * ELA_BLOCK), "h": int(bhei * ELA_BLOCK),
                    "blocks": count, "mean_error": round(cluster_energy, 3),
                })
        anomaly_percent = 100.0 * float(kept.sum()) / float(max(int(textured.sum()), 1))

        # Transparency figure: hottest 32x32 block vs the median 32x32 block (textured blocks only)
        b32h, b32w = h // 32, w // 32
        if b32h >= 2 and b32w >= 2:
            e32 = cv2.resize(diff[:b32h * 32, :b32w * 32].astype(np.float32), (b32w, b32h), interpolation=cv2.INTER_AREA)
            g32 = cv2.resize(grad[:b32h * 32, :b32w * 32].astype(np.float32), (b32w, b32h), interpolation=cv2.INTER_AREA) * 2.0
            t32 = g32 > 4.0
            vals32 = e32[t32] if int(t32.sum()) >= 8 else e32.ravel()
            med32 = float(np.median(vals32))
            peak_ratio = float(vals32.max()) / max(med32, 0.05)
            median_block_error = med32
        tampered = bool(regions) and anomaly_percent >= cfg["tamper_percent"]

        # Outline suspicious regions on the heatmap
        for r in regions:
            x0, y0 = int(r["x"] * pv_scale), int(r["y"] * pv_scale)
            x1, y1 = int((r["x"] + r["w"]) * pv_scale), int((r["y"] + r["h"]) * pv_scale)
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), 2)
            cv2.rectangle(overlay, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 0, 255), 1)

    integrity = 100.0 - min(100.0, anomaly_percent * 6.0 + (25.0 if tampered else 0.0))
    integrity = float(max(0.0, min(100.0, integrity)))

    label = "TAMPERING DETECTED" if tampered else "COMPRESSION CONSISTENT"
    color = (0, 0, 255) if tampered else (0, 200, 0)
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(overlay, f"ELA q{ELA_QUALITY} | {label} | anomaly {anomaly_percent:.2f}%",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    ok, enc = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 82])
    heatmap_jpeg = enc.tobytes() if ok else b""
    if output_ela_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_ela_path)), exist_ok=True)
        with open(output_ela_path, "wb") as fh:
            fh.write(heatmap_jpeg)
    strong = tampered and kept_largest >= cfg["critical_cluster"]

    return {
        "profile": profile if profile in ELA_PROFILES else "document",
        "critical_splice": bool(strong),
        "tampered": bool(tampered),
        "anomaly_percent": round(float(anomaly_percent), 3),
        "integrity_score": round(integrity, 2),
        "suspicious_regions": regions[:12],
        "largest_cluster_blocks": int(largest_cluster),
        "largest_flagged_cluster_blocks": int(kept_largest),
        "peak_median_ratio": round(peak_ratio, 2),
        "median_block_error_32px": round(median_block_error, 4),
        "global_mean_error": round(global_mean_error, 4),
        "max_error": round(max_diff, 2),
        "baseline_error": round(baseline, 5),
        "chroma_subsampling": {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(subsampling, "unknown"),
        "jpeg_quality_probe": ELA_QUALITY,
        "source_format": source_format,
        "downscaled": downscaled,
        "heatmap_path": output_ela_path,
        "heatmap_jpeg": heatmap_jpeg,
        "note": ("Source is not a JPEG; ELA is less reliable on lossless/re-encoded images."
                 if source_format and source_format not in ("JPEG", "JPG", "MPO") else ""),
    }


# =========================================================================== #
# LAYER 2 - MRZ OCR + ICAO 9303 CHECKSUMS
# =========================================================================== #
_DIGIT_FIX = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "T": "1", "Z": "2",
              "S": "5", "B": "8", "G": "6", "A": "4", "<": "0"}
_ALPHA_FIX = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A"}

# TD3 line 2 layout: positions that must be digits (DOB, DOB cd, expiry, expiry cd, doc cd, composite)
_TD3_L2_NUMERIC = list(range(13, 20)) + list(range(21, 28)) + [9, 43]
_TD3_L2_ALPHA = list(range(10, 13))


def _icao_value(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    if "A" <= ch <= "Z":
        return ord(ch) - 55
    return 0


def icao_check_digit(data: str) -> str:
    """ICAO 9303 7-3-1 weighted modulo-10 check digit."""
    weights = (7, 3, 1)
    return str(sum(_icao_value(c) * weights[i % 3] for i, c in enumerate(data)) % 10)


def _preprocess_for_ocr(bgr: np.ndarray, target_width: int = 1800) -> np.ndarray:
    """Upscale -> grayscale -> bilateral denoise -> Otsu binarisation (dark text on white)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    scale = float(np.clip(target_width / float(max(w, 1)), 1.0, 3.0))
    if scale > 1.01:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = cv2.bitwise_not(th)
    return th


def _mrz_check_total(l1: str) -> int:
    return 3 if l1.startswith("V") else 4


def _mrz_check_score(l1: str, l2: str) -> int:
    """Number of ICAO check digits in a candidate read that verify (TD3: 4 incl. composite; MRV-A: 3)."""
    if len(l2) < 44:
        return 0
    score = sum(icao_check_digit(l2[a:b]) == l2[b] for a, b in ((0, 9), (13, 19), (21, 27)))
    if not l1.startswith("V"):
        score += icao_check_digit(l2[0:10] + l2[13:20] + l2[21:43]) == l2[43]
    return int(score)


def _mrz_band_variants(bgr: np.ndarray) -> List[np.ndarray]:
    """Alternative binarisations of the MRZ strip (bottom of a TD3 / MRV-A page)."""
    h, w = bgr.shape[:2]
    strip = cv2.cvtColor(bgr[int(h * 0.76):, :], cv2.COLOR_BGR2GRAY)
    scale = float(np.clip(2400.0 / max(w, 1), 1.0, 3.0))
    big = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    out = []
    g = cv2.GaussianBlur(big, (3, 3), 0)
    _, a = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out.append(a)
    m = cv2.medianBlur(big, 5)
    b = cv2.adaptiveThreshold(m, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    out.append(b)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(big)
    _, c = cv2.threshold(cv2.GaussianBlur(clahe, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out.append(cv2.morphologyEx(c, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)))
    return [v if v.mean() >= 127 else cv2.bitwise_not(v) for v in out]


def _mrz_cell_line2(binary: np.ndarray, line_read: str) -> Optional[str]:
    """
    Re-read MRZ line 2 one character cell at a time. MRZ fonts are monospaced (44 cells per line),
    so the line can be cut at a fixed pitch and each glyph classified on its own; this avoids the
    LSTM occasionally dropping or merging a glyph inside long runs such as '097<<<'. Cells the
    single-glyph pass cannot read keep the character from the whole-line read.
    """
    ink = (binary < 128).astype(np.uint8)
    rows = ink.sum(axis=1)
    on = rows > max(3, int(0.004 * binary.shape[1]))
    runs, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > 12:
                runs.append((start, i))
            start = None
    if start is not None and len(on) - start > 12:
        runs.append((start, len(on)))
    if not runs:
        return None
    y0, y1 = runs[-1]
    cols = np.where(ink[y0:y1].sum(axis=0) > 0)[0]
    if cols.size < 50:
        return None
    x0, x1 = int(cols[0]), int(cols[-1])
    pitch = (x1 - x0) / 43.8
    pad = int(0.3 * (y1 - y0))
    cfg = "--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
    band = binary[max(0, y0 - pad):y1 + pad]
    # Re-typeset the 44 cells with a wide gap between glyphs, in groups of 11, and read each group
    # in one call: isolated glyphs cannot be merged or dropped, and it costs only 4 OCR calls.
    out = ""
    gap = np.full((band.shape[0], int(pitch * 0.9)), 255, np.uint8)
    for g in range(4):
        cells = []
        for i in range(11 * g, 11 * g + 11):
            a = int(max(0, x0 + (i - 0.1) * pitch))
            b = int(min(binary.shape[1], x0 + (i + 0.95) * pitch))
            cells += [band[:, a:b], gap]
        strip = cv2.copyMakeBorder(np.hstack(cells), 20, 20, 30, 30, cv2.BORDER_CONSTANT, value=255)
        try:
            t = _clean_mrz_line(pytesseract.image_to_string(strip, config=cfg))
        except Exception:  # noqa: BLE001
            return None
        if len(t) != 11:
            t = (line_read[11 * g:11 * g + 11] if len(line_read) >= 11 * g + 11 else _fit_length(t, 11))
        out += t
    # Letter fields (nationality, sex) carry no check digit: keep the whole-line read for those.
    if len(line_read) == 44 and len(out) == 44:
        out = list(out)
        for i in (10, 11, 12, 20):
            if line_read[i].isalpha() or line_read[i] == "<":
                out[i] = line_read[i]
        out = "".join(out)
    return _repair_td3_line2(out)


def _clean_mrz_line(line: str) -> str:
    s = line.upper().replace(" ", "").replace("«", "<").replace("‹", "<")
    s = s.replace("{", "<").replace("(", "<").replace("[", "<")
    return re.sub(r"[^A-Z0-9<]", "", s)


def _fit_length(line: str, target: int = 44) -> str:
    """Normalise an OCR'd MRZ line to exactly 44 characters."""
    if len(line) == target:
        return line
    if len(line) > target:
        # Remove surplus filler from the longest '<' run first (OCR often adds/drops fillers)
        excess = len(line) - target
        runs = [(m.start(), m.end()) for m in re.finditer(r"<{2,}", line)]
        runs.sort(key=lambda r: r[1] - r[0], reverse=True)
        if runs and (runs[0][1] - runs[0][0]) > excess:
            st, en = runs[0]
            return line[:st] + "<" * (en - st - excess) + line[en:]
        return line[:target]
    deficit = target - len(line)
    runs = [(m.start(), m.end()) for m in re.finditer(r"<{2,}", line)]
    if runs:
        runs.sort(key=lambda r: r[1] - r[0], reverse=True)
        st, en = runs[0]
        return line[:st] + "<" * (en - st + deficit) + line[en:]
    return line.ljust(target, "<")


def _repair_td3_line2(line2: str) -> str:
    """Positional OCR repair: digits where ICAO mandates digits, letters where it mandates letters."""
    chars = list(line2)
    for i in _TD3_L2_NUMERIC:
        if i < len(chars) and not chars[i].isdigit():
            chars[i] = _DIGIT_FIX.get(chars[i], chars[i])
    for i in _TD3_L2_ALPHA:
        if i < len(chars) and chars[i].isdigit():
            chars[i] = _ALPHA_FIX.get(chars[i], chars[i])
    if len(chars) > 20 and chars[20] not in ("M", "F", "<", "X"):
        chars[20] = {"H": "M", "N": "M", "E": "F", "P": "F"}.get(chars[20], "<")
    return "".join(chars)


def _find_td3_lines(text: str) -> Optional[Tuple[str, str]]:
    """Locate the two 44-char TD3 lines in raw OCR output."""
    raw = [_clean_mrz_line(l) for l in text.splitlines()]
    cand = [l for l in raw if len(l) >= 30]
    for i in range(len(cand) - 1):
        l1, l2 = cand[i], cand[i + 1]
        if l1[:1] in ("P", "V") and ("<<" in l1) and sum(c.isdigit() for c in l2) >= 12:
            l1 = l1 if l1[1:2] in ("<",) or l1[1:2].isalpha() else l1[0] + "<" + l1[2:]
            return _repair_mrz_line1(_fit_length(l1)), _repair_td3_line2(_fit_length(l2))
    # Looser: any line pair whose second line looks like a TD3 data line
    for i in range(len(cand) - 1):
        l2 = cand[i + 1]
        if re.match(r"^[A-Z0-9<]{9}[0-9][A-Z<]{3}[0-9]{6}", l2):
            l1 = cand[i]
            if l1[:1] not in ("P", "V"):
                l1 = "P" + l1[1:]
            return _repair_mrz_line1(_fit_length(l1)), _repair_td3_line2(_fit_length(l2))
    return None


def _repair_mrz_line1(line1: str) -> str:
    """Line 1 of TD3 / MRV-A holds only letters and fillers after the type: map OCR digit slips back."""
    head, rest = line1[:2], line1[2:]
    return head + "".join(_ALPHA_FIX.get(c, c) if c.isdigit() else c for c in rest)


def _yymmdd_to_date(s: str, kind: str) -> Optional[date]:
    """Resolve the century of an MRZ YYMMDD date. DOB is in the past; expiry within ~20y."""
    if not re.fullmatch(r"\d{6}", s or ""):
        return None
    yy, mm, dd = int(s[:2]), int(s[2:4]), int(s[4:6])
    now = _utcnow()
    if kind == "dob":
        year = 2000 + yy if 2000 + yy <= now.year else 1900 + yy
    else:
        year = 2000 + yy if 2000 + yy <= now.year + 30 else 1900 + yy
    try:
        return date(year, mm, dd)
    except ValueError:
        return None


_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def _parse_any_date(token: str) -> Optional[date]:
    token = token.strip().upper().replace(",", " ")
    patterns = [
        (r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", "ymd"),
        (r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", "dmy"),
        (r"(\d{1,2})\s*([A-Z]{3})[A-Z]*\s*(\d{4})", "dMy"),
        (r"([A-Z]{3})[A-Z]*\s*(\d{1,2})\s+(\d{4})", "Mdy"),
    ]
    for pat, kind in patterns:
        m = re.search(pat, token)
        if not m:
            continue
        try:
            if kind == "ymd":
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if kind == "dmy":
                d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if mo > 12 and d <= 12:
                    d, mo = mo, d
                return date(y, mo, d)
            if kind == "dMy" and m.group(2)[:3] in _MONTHS:
                return date(int(m.group(3)), _MONTHS[m.group(2)[:3]], int(m.group(1)))
            if kind == "Mdy" and m.group(1)[:3] in _MONTHS:
                return date(int(m.group(3)), _MONTHS[m.group(1)[:3]], int(m.group(2)))
        except ValueError:
            continue
    return None


_DATE_TOKEN = r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{1,2}\s*[A-Z]{3}[A-Z]*\s*\d{4}|[A-Z]{3}[A-Z]*\s*\d{1,2},?\s+\d{4})"


def _regex_fallback_parse(text: str) -> Dict[str, Any]:
    """Heuristic parser for non-MRZ IDs (national IDs, visas, residence permits)."""
    up = text.upper()
    lines = [l.strip() for l in up.splitlines() if l.strip()]
    result: Dict[str, Any] = {"doc_number": None, "surname": None, "given_names": None,
                              "nationality": None, "dob": None, "expiry_date": None, "document_type": "ID"}

    if re.search(r"\bVISA\b", up):
        result["document_type"] = "VISA"
    elif re.search(r"\bPERMIT\b|\bRESIDEN", up):
        result["document_type"] = "PERMIT"
    elif re.search(r"\bPASSPORT\b", up):
        result["document_type"] = "PASSPORT"

    num_pat = re.compile(
        r"(?:DOC(?:UMENT)?|CARD|ID|PASSPORT|VISA|PERMIT|LICEN[CS]E|SERIAL|NUMBER|NO|N[O°º])\s*"
        r"(?:NO\.?|NUMBER|NUM|#|N[O°º])?\s*[:.#/-]?\s*([A-Z0-9][A-Z0-9 -]{4,16}[A-Z0-9])")
    for l in lines:
        m = num_pat.search(l)
        if m:
            cand = re.sub(r"[ -]", "", m.group(1))
            if 5 <= len(cand) <= 15 and re.search(r"\d", cand):
                result["doc_number"] = cand
                break
    if not result["doc_number"]:
        m = re.search(r"\b([A-Z]{1,2}\d{6,9}|\d{8,12})\b", up)
        if m:
            result["doc_number"] = m.group(1)

    def date_after(labels: str) -> Optional[date]:
        for idx, l in enumerate(lines):
            if re.search(labels, l):
                tail = re.split(labels, l, maxsplit=1)[-1]
                m = re.search(_DATE_TOKEN, tail)
                if not m and idx + 1 < len(lines):
                    m = re.search(_DATE_TOKEN, lines[idx + 1])
                if m:
                    d = _parse_any_date(m.group(1))
                    if d:
                        return d
        return None

    dob = date_after(r"BIRTH|\bDOB\b|D\.O\.B|NAISSANCE|NACIMIENTO|GEBURT")
    exp = date_after(r"EXPIR|VALID\s*(?:UNTIL|THRU|TO)|EXP\b|\bEXP\.|UNTIL|D'EXPIRATION|CADUCIDAD")
    if not dob or not exp:
        all_dates = sorted({d for d in (_parse_any_date(t) for t in re.findall(_DATE_TOKEN, up)) if d})
        if all_dates:
            if not dob:
                dob = all_dates[0]
            if not exp and len(all_dates) > 1:
                exp = all_dates[-1]
    result["dob"] = dob.isoformat() if dob else None
    result["expiry_date"] = exp.isoformat() if exp else None

    for idx, l in enumerate(lines):
        m = re.search(r"(?:SURNAME|LAST\s*NAME|FAMILY\s*NAME|NOM)\s*[:/]?\s*([A-Z][A-Z' -]{1,40})?$", l)
        if m:
            val = (m.group(1) or "").strip()
            if not val and idx + 1 < len(lines):
                val = lines[idx + 1]
            result["surname"] = re.sub(r"[^A-Z' -]", "", val).strip() or None
        m = re.search(r"(?:GIVEN\s*NAMES?|FIRST\s*NAME|FORENAMES?|PRENOMS?)\s*[:/]?\s*([A-Z][A-Z' -]{1,40})?$", l)
        if m:
            val = (m.group(1) or "").strip()
            if not val and idx + 1 < len(lines):
                val = lines[idx + 1]
            result["given_names"] = re.sub(r"[^A-Z' -]", "", val).strip() or None
        if not result["surname"]:
            m = re.search(r"^(?:FULL\s*)?NAME\s*[:/]?\s*([A-Z][A-Z' -]{2,60})$", l)
            if m:
                parts = m.group(1).split()
                result["surname"] = parts[-1] if parts else None
                result["given_names"] = " ".join(parts[:-1]) or None
        m = re.search(r"NATIONALITY\s*[:/]?\s*([A-Z]{3,20})", l)
        if m and not result["nationality"]:
            result["nationality"] = m.group(1)[:3]
    return result


_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}

# Printed labels of an ICAO MRV-A visa sticker (the value is printed directly under its label)
_VISA_LABELS = {
    "valid_from": ["FROM"],
    "valid_until": ["UNTIL"],
    "visa_type": ["TYPE", "OF", "VISA"],
    "stay_duration": ["DURATION", "OF", "STAY"],
    "entries": ["OF", "ENTRIES"],
    "visa_number": ["VISA", "NO."],
}


def _parse_printed_date(text: str) -> Optional[date]:
    m = re.search(r"(\d{1,2})\s*([A-Z]{3})\s*(\d{4})", text.upper().replace("0CT", "OCT"))
    if not m or m.group(2) not in _MONTHS:
        return None
    try:
        return date(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
    except ValueError:
        return None


def extract_visa_fields(bgr: np.ndarray, mrz: Dict[str, Any]) -> Dict[str, Any]:
    """
    Read the printed visa fields (type, entries, duration of stay, validity window) by
    locating each printed label with Tesseract word boxes and reading the words printed
    directly beneath it. The visa number and "valid until" date are cross-checked against
    the MRZ, which carries check digits for both.
    """
    h, w = bgr.shape[:2]
    scale = 1800.0 / w
    img = cv2.resize(bgr, (1800, int(h * scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img[: int(img.shape[0] * 0.78)], cv2.COLOR_BGR2GRAY)
    data = pytesseract.image_to_data(gray, config="--oem 1 --psm 11", output_type=pytesseract.Output.DICT)
    words = [{"t": t.strip(), "u": t.strip().upper(), "x": data["left"][i], "y": data["top"][i],
              "w": data["width"][i], "h": data["height"][i]}
             for i, t in enumerate(data["text"]) if t and t.strip()]

    def find_label(seq: List[str]) -> Optional[Dict[str, int]]:
        for i, wd in enumerate(words):
            if wd["u"] != seq[0]:
                continue
            run = [wd]
            for nxt in seq[1:]:
                cand = [v for v in words if v["u"] == nxt and abs(v["y"] - wd["y"]) < 12 and 0 < v["x"] - run[-1]["x"] < 260]
                if not cand:
                    break
                run.append(min(cand, key=lambda v: v["x"]))
            if len(run) == len(seq):
                return {"x": run[0]["x"], "y": run[0]["y"], "h": max(v["h"] for v in run)}
        return None

    def value_under(label: Dict[str, int]) -> str:
        lo, hi = label["y"] + label["h"] * 0.9, label["y"] + label["h"] * 5.0
        row = [v for v in words if lo < v["y"] < hi and label["x"] - 60 <= v["x"] < label["x"] + 320]
        if not row:
            return ""
        top = min(v["y"] for v in row)
        return " ".join(v["t"] for v in sorted((v for v in row if v["y"] - top < 14), key=lambda v: v["x"]))

    raw: Dict[str, str] = {}
    for key, seq in _VISA_LABELS.items():
        lab = find_label(seq)
        raw[key] = value_under(lab) if lab else ""

    vtype = re.sub(r"[^A-Z]", "", raw["visa_type"].upper())[:1] or None
    entries_raw = raw["entries"].upper()
    if "MULT" in entries_raw:
        entries = "Multiple"
    else:
        m = re.search(r"\d+", entries_raw)
        entries = {"1": "Single", "2": "Double"}.get(m.group(0), m.group(0)) if m else None
    m = re.search(r"(\d{1,3})\s*DAY", raw["stay_duration"].upper())
    stay_days = int(m.group(1)) if m else None
    valid_from = _parse_printed_date(raw["valid_from"])
    printed_until = _parse_printed_date(raw["valid_until"])
    until = date.fromisoformat(mrz["expiry_date"]) if mrz.get("expiry_date") else printed_until

    today = _utcnow().date()
    if until and until < today:
        entry_status = "EXPIRED"
    elif valid_from and today < valid_from:
        entry_status = "NOT YET VALID"
    elif until:
        entry_status = "VALID FOR ENTRY"
    else:
        entry_status = "UNKNOWN"
    printed_number = re.sub(r"[^A-Z0-9]", "", raw["visa_number"].upper().replace("$", "S"))
    return {
        "visa_number": mrz.get("doc_number") or printed_number or None,
        "printed_visa_number": printed_number or None,
        "visa_type": vtype,
        "visa_type_label": {"A": "Airport transit", "B": "Transit", "C": "Short stay",
                            "D": "Long stay (national)"}.get(vtype or "", None),
        "entries": entries,
        "stay_duration_days": stay_days,
        "valid_from": valid_from.isoformat() if valid_from else None,
        "valid_until": until.isoformat() if until else None,
        "printed_until_matches_mrz": (printed_until == until) if printed_until and until else None,
        "entry_status": entry_status,
        "days_remaining": (until - today).days if until and entry_status == "VALID FOR ENTRY" else None,
        "raw": raw,
    }


# =========================================================================== #
# IMAGE METADATA (EXIF / XMP) ANALYSIS
# =========================================================================== #
EDITING_SOFTWARE = ("photoshop", "gimp", "canva", "lightroom", "affinity", "pixelmator", "paint.net",
                    "picsart", "snapseed", "photopea", "corel", "paintshop", "fotor", "facetune", "pixlr")
_EXIF_DT_FORMAT = "%Y:%m:%d %H:%M:%S"


def _exif_dt(value: Any) -> Optional[datetime]:
    try:
        return datetime.strptime(str(value).strip("\x00 ").strip(), _EXIF_DT_FORMAT)
    except (TypeError, ValueError):
        return None


def analyze_image_metadata(image_path: ImageSource) -> Dict[str, Any]:
    """
    Inspect EXIF (Pillow getexif) and embedded XMP for signs of editing:
      - Software / ProcessingSoftware / XMP CreatorTool naming an image editor
      - a modification time (DateTime) later than the capture time (DateTimeOriginal)
    Missing metadata is reported but is not suspicious on its own: webcams, scanners
    and messaging apps often strip it.
    """
    with Image.open(_as_file(image_path)) as im:
        exif = im.getexif()
        xmp_raw = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp") or b""
        try:
            sub = exif.get_ifd(0x8769)          # Exif sub-IFD: DateTimeOriginal / Digitized
        except Exception:  # noqa: BLE001
            sub = {}
    if isinstance(xmp_raw, bytes):
        xmp = xmp_raw.decode("utf-8", "ignore")
    else:
        xmp = str(xmp_raw)

    def tag(key: int) -> Optional[str]:
        v = exif.get(key)
        if v is None:
            v = sub.get(key) if hasattr(sub, "get") else None
        if isinstance(v, bytes):
            v = v.decode("utf-8", "ignore")
        v = str(v).strip("\x00 ").strip() if v is not None else None
        return v or None

    make, model, software = tag(0x010F), tag(0x0110), tag(0x0131)
    processing = tag(0x000B)
    modified, original, digitized = tag(0x0132), tag(0x9003), tag(0x9004)
    creator_tool = None
    m = re.search(r'CreatorTool(?:="|>)([^"<]+)', xmp)
    if m:
        creator_tool = m.group(1).strip()

    texts = [t for t in (software, processing, creator_tool) if t]
    hits = sorted({name for name in EDITING_SOFTWARE for t in texts if name in t.lower()})
    if not hits and re.search(r"photoshop:|xmpMM:History|stEvt:softwareAgent", xmp):
        hits = ["edit history in XMP"]

    dt_mod, dt_orig = _exif_dt(modified), _exif_dt(original) or _exif_dt(digitized)
    gap = (dt_mod - dt_orig).total_seconds() if dt_mod and dt_orig else None
    timestamp_mismatch = gap is not None and gap > 60

    present = bool(len(exif) or xmp)
    if hits:
        status = "EDITING SOFTWARE DETECTED"
    elif timestamp_mismatch:
        status = "MODIFIED AFTER CAPTURE"
    elif not present:
        status = "NO METADATA"
    else:
        status = "CONSISTENT"
    return {
        "status": status,
        "metadata_present": present,
        "tag_count": int(len(exif)) + (int(len(sub)) if hasattr(sub, "__len__") else 0),
        "make": make, "model": model, "software": software or processing, "creator_tool": creator_tool,
        "editing_software": hits,
        "created": original or digitized, "modified": modified,
        "modified_after_capture_seconds": int(gap) if gap is not None else None,
        "timestamp_mismatch": bool(timestamp_mismatch),
    }


# --------------------------------------------------------------------------- #
# TD1 (ID-card) MRZ: 3 lines x 30 characters
# --------------------------------------------------------------------------- #
def _to_digits(s: str) -> str:
    return "".join(_DIGIT_FIX.get(c, c) if not c.isdigit() else c for c in s)


def _to_alpha(s: str) -> str:
    return "".join(_ALPHA_FIX.get(c, c) if c.isdigit() else c for c in s)


def _find_td1_lines(text: str) -> Optional[Tuple[str, str, str]]:
    """Locate the three 30-char TD1 lines in raw OCR output and repair fixed-type positions."""
    raw = [_clean_mrz_line(l) for l in text.splitlines()]
    cand = [l for l in raw if 22 <= len(l) <= 36]
    for i in range(len(cand) - 2):
        l1, l2, l3 = cand[i], cand[i + 1], cand[i + 2]
        if l1[:1] not in ("I", "A", "C", "1") or sum(c.isdigit() for c in l2[:15]) < 10 or "<<" not in l3:
            continue
        l1, l2, l3 = (_fit_length(x, 30) for x in (l1, l2, l3))
        l1 = _to_alpha(l1[0:5]).replace("1", "I") + l1[5:]
        l1 = ("I" if l1[0] == "1" else l1[0]) + l1[1:]
        l2 = (_to_digits(l2[0:7]) + _to_alpha(l2[7]) + _to_digits(l2[8:15]) + _to_alpha(l2[15:18])
              + l2[18:29] + _to_digits(l2[29]))
        l3 = _to_alpha(l3)
        return l1, l2, l3
    return None


def _td1_check_details(l1: str, l2: str) -> Dict[str, Dict[str, Any]]:
    comp_src = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
    details = {
        "document_number": {"field": l1[5:14], "found": l1[14], "expected": icao_check_digit(l1[5:14])},
        "date_of_birth": {"field": l2[0:6], "found": l2[6], "expected": icao_check_digit(l2[0:6])},
        "expiry_date": {"field": l2[8:14], "found": l2[14], "expected": icao_check_digit(l2[8:14])},
        "composite": {"field": comp_src, "found": l2[29], "expected": icao_check_digit(comp_src)},
    }
    for v in details.values():
        v["valid"] = v["found"] == v["expected"]
    return details


def _read_td1(bgr: np.ndarray, texts: List[str]) -> Optional[Tuple[str, str, str]]:
    """Best TD1 read from the given OCR texts, re-reading the MRZ strip with other
    binarisations until every check digit agrees (the TD3 multi-pass idea)."""
    best, best_score = None, -1
    for t in texts:
        lines = _find_td1_lines(t or "")
        if lines:
            score = sum(v["valid"] for v in _td1_check_details(lines[0], lines[1]).values())
            if score > best_score:
                best, best_score = lines, score
    if best is not None and best_score >= 4:
        return best
    for variant in _mrz_band_variants(bgr):
        try:
            t2 = pytesseract.image_to_string(variant, config=TESSERACT_MRZ_CONFIG)
        except Exception:  # noqa: BLE001
            continue
        lines = _find_td1_lines(t2)
        if lines:
            score = sum(v["valid"] for v in _td1_check_details(lines[0], lines[1]).values())
            if score > best_score:
                best, best_score = lines, score
            if score >= 4:
                break
    return best


def _apply_td1(out: Dict[str, Any], l1: str, l2: str, l3: str) -> None:
    details = _td1_check_details(l1, l2)
    hash_failures = [k for k, v in details.items() if not v["valid"]]
    name = l3.split("<<", 1)
    out.update({
        "mrz_found": True, "mrz_type": "TD1", "mrz_lines": [l1, l2, l3], "parser": "ICAO-9303-TD1",
        "checksum_details": details,
        "checksum_errors": [f"false {k.replace('_', ' ')} hash" for k in hash_failures],
        "checksum_valid": not hash_failures,
        "doc_number": l1[5:14].replace("<", ""),
        "issuing_state": l1[2:5].replace("<", "") or None,
        "document_type": l1[0:2].replace("<", ""),
        "nationality": l2[15:18].replace("<", "") or None,
        "sex": l2[7],
        "surname": name[0].replace("<", " ").strip() or None,
        "given_names": name[1].replace("<", " ").strip() if len(name) > 1 else None,
    })
    if hash_failures:
        out["forgery_alert"] = ("FORGERY ALERT: MRZ Checksum Mismatch ("
                                + ", ".join(k.replace("_", " ").upper() for k in hash_failures) + ")")
    dob_d, exp_d = _yymmdd_to_date(l2[0:6], "dob"), _yymmdd_to_date(l2[8:14], "exp")
    out["dob"] = dob_d.isoformat() if dob_d else None
    out["expiry_date"] = exp_d.isoformat() if exp_d else None
    if dob_d is None:
        out["checksum_errors"].append("invalid date of birth")
    if exp_d is None:
        out["checksum_errors"].append("invalid expiry date")


# --------------------------------------------------------------------------- #
# Driving licence (EU numbered-field format, no MRZ)
# --------------------------------------------------------------------------- #
def licence_number_body(surname: str, given: str, dob: date, sex: str) -> str:
    """Characters 1-14 of a Utopia licence number (DVLA-style): surname(5, 9-padded),
    decade of birth, month (+50 for women), day, year digit, two initials, '9'."""
    sur = "".join(ch for ch in surname.upper() if ch.isalpha())[:5].ljust(5, "9")
    month = dob.month + (50 if sex == "F" else 0)
    initials = "".join(p[0] for p in given.upper().split()[:2]).ljust(2, "9")
    return f"{sur}{str(dob.year)[2]}{month:02d}{dob.day:02d}{str(dob.year)[3]}{initials}9"


def _dl_date(s: str) -> Optional[date]:
    m = re.search(r"(\d{2})[.\-/ ](\d{2})[.\-/ ](\d{4})", s or "")
    if not m:
        return None
    try:
        return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None


def _normalise_dl_number(number: str) -> str:
    """Undo the usual OCR letter/digit swaps by position: surname and initials are letters
    (or 9 padding), the birth-date block is digits."""
    if len(number) != 15:
        return number
    to_letter = {"0": "O", "1": "I", "5": "S", "8": "B"}
    to_digit = {"O": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"}
    chars = list(number)
    for i in list(range(0, 5)) + [11, 12]:
        if chars[i] != "9":
            chars[i] = to_letter.get(chars[i], chars[i])
    for i in range(5, 11):
        chars[i] = to_digit.get(chars[i], chars[i])
    return "".join(chars)


def parse_driving_licence(text: str) -> Optional[Dict[str, Any]]:
    """Read an EU-format driving licence (fields 1, 2, 3, 4a, 4b, 4c, 5, 9) and check that
    the licence number encodes the printed surname, initials and birth date and carries a
    valid ICAO 7-3-1 check digit. Returns None when the text is not a driving licence."""
    up = (text or "").upper()
    if not re.search(r"DRIVING\s*LICEN[CS]E|PERMIS\s*DE\s*CONDUIRE|F[UÜ]HRERSCHEIN", up):
        return None
    fields: Dict[str, str] = {}
    for line in up.splitlines():
        # Split on every field label so an empty field ("7.") cannot swallow the next one
        parts = re.split(r"(?:(?<=\s)|^)(4[ABC]|[1-9])[.,](?=\s)", line)
        for i in range(1, len(parts) - 1, 2):
            val = parts[i + 1].strip()
            if val:
                fields.setdefault(parts[i], val)
    surname = re.sub(r"[^A-Z' -]", "", fields.get("1", "")).strip() or None
    given = re.sub(r"[^A-Z' -]", "", fields.get("2", "")).strip() or None
    dob = _dl_date(fields.get("3", ""))
    issue = _dl_date(fields.get("4A", ""))
    expiry = _dl_date(fields.get("4B", ""))
    number = re.sub(r"[^A-Z0-9]", "", fields.get("5", "").split(" ")[0]) or None
    if not number:   # label "5." misread (e.g. "=."): fall back to the licence-number pattern itself
        m = re.search(r"(?<![A-Z0-9])([A-Z0-9]{5}[0-9OI]{6}[A-Z0-9]{2}9[0-9A-Z])(?![A-Z0-9])", up)
        number = m.group(1) if m else None
    number = _normalise_dl_number(number) if number else None
    if number and len(number) == 16:   # OCR printed one glyph twice: the check digit shows which one
        shorter = {_normalise_dl_number(number[:i] + number[i + 1:]) for i in range(16)}
        shorter = [n for n in shorter if re.fullmatch(r"[A-Z9]{5}\d{6}[A-Z9]{2}9\d", n) and icao_check_digit(n[:14]) == n[14]]
        number = shorter[0] if len(shorter) == 1 else number
    categories = fields.get("9")
    if not expiry:   # OCR sometimes drops the "b"; the later of the two 4x dates is the expiry
        dates = sorted(d for d in (_dl_date(v) for k, v in fields.items() if k.startswith("4")) if d)
        expiry = dates[-1] if len(dates) >= 2 else expiry
    details: Dict[str, Dict[str, Any]] = {}
    sex = None
    if number and len(number) == 15:
        body = number[:14]
        details["licence_check_digit"] = {"field": body, "found": number[14], "expected": icao_check_digit(body),
                                          "valid": number[14] == icao_check_digit(body)}
        try:
            mm = int(_to_digits(number[6:8]))
            sex = "F" if mm > 50 else "M"
        except ValueError:
            sex = None
        if surname and given and dob and sex:
            expected = licence_number_body(surname, given, dob, sex)
            details["licence_holder_encoding"] = {"field": body, "found": body, "expected": expected,
                                                  "valid": body == expected or (
                                                      # "JO MEERA" read as "JOMEERA": the second initial is unknown
                                                      " " not in given and body[12] in given[1:]
                                                      and body[:12] + "9" + body[13:] == expected)}
    valid = bool(details) and all(v["valid"] for v in details.values())
    return {
        "doc_number": number, "surname": surname, "given_names": given,
        "dob": dob.isoformat() if dob else None, "expiry_date": expiry.isoformat() if expiry else None,
        "issue_date": issue.isoformat() if issue else None, "sex": sex, "categories": categories,
        "document_type": "DL", "checksum_details": details, "checksum_valid": valid if details else None,
        "fields": fields,
    }


def extract_and_verify_mrz(image_path: ImageSource, full: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    OCR the Machine Readable Zone and verify every ICAO 9303 check digit.

    Returns parsed identity fields plus checksum results. A DOB/expiry/number
    edit that does not recompute the check digits raises
    'FORGERY ALERT: MRZ Checksum Mismatch'.

    ``full`` is the straightened page at full detail. mrz_reader reads it line by line, several
    times if needed, and says whether a failed check digit was confirmed. A failure that was not
    confirmed sets ``mrz_unreadable``: the officer is asked for a better photo, no forgery is claimed.
    """
    bgr = _load_bgr(image_path)
    h, w = bgr.shape[:2]
    out: Dict[str, Any] = {
        "mrz_found": False, "mrz_type": None, "mrz_lines": [], "checksum_valid": None,
        "checksum_details": {}, "checksum_errors": [], "forgery_alert": None,
        "doc_number": None, "surname": None, "given_names": None, "full_name": None,
        "nationality": None, "issuing_state": None, "sex": None, "dob": None, "expiry_date": None,
        "is_expired": None, "days_to_expiry": None, "document_type": None,
        "parser": None, "ocr_ok": False, "raw_text": "",
    }

    read = None
    try:
        read = mrz_reader.read_mrz(full if full is not None else bgr)
        out["ocr_ok"] = True
    except pytesseract.TesseractNotFoundError:
        out["ocr_error"] = "Tesseract binary not installed on server"
        return out
    except Exception as exc:  # noqa: BLE001 - fall back to the whole-band read below
        out["ocr_error"] = f"MRZ line reader failed: {exc}"

    # Fallback when no MRZ lines were located: read the bottom band of the page in one go
    band = bgr[int(h * 0.62):, :]
    text = "\n".join(read["lines"]) if read else ""
    try:
        text = text or pytesseract.image_to_string(_preprocess_for_ocr(band), config=TESSERACT_MRZ_CONFIG)
        out["ocr_ok"] = True
    except pytesseract.TesseractNotFoundError:
        out["ocr_error"] = "Tesseract binary not installed on server"
        return out
    except Exception as exc:  # noqa: BLE001 - OCR engine failures must not crash the scan
        out["ocr_error"] = f"OCR failure: {exc}"

    td1_read = tuple(read["lines"]) if read and read["kind"] == "TD1" else None
    lines = tuple(read["lines"]) if read and not td1_read else (None if read else _find_td3_lines(text))
    # Fast path: one Tesseract pass (--oem 1 --psm 6) over the MRZ band. Only when that read
    # leaves an ICAO check digit unconfirmed is line 2 re-read once at the MRZ's fixed glyph
    # pitch (OCR-B is monospaced: 44 cells), which fixes the LSTM's habit of dropping a glyph
    # inside runs such as '090<<<'. A forged digit fails in every read, because the printed
    # digit itself is wrong, so the retry can never turn a forgery into a pass.
    if not read and out["ocr_ok"] and lines is not None and _mrz_check_score(*lines) < _mrz_check_total(lines[0]):
        best_score = _mrz_check_score(*lines)
        for variant in _mrz_band_variants(bgr)[:2]:
            l2c = _mrz_cell_line2(variant, lines[1])
            if l2c and _mrz_check_score(lines[0], l2c) > best_score:
                lines, best_score = (lines[0], l2c), _mrz_check_score(lines[0], l2c)
            if best_score >= _mrz_check_total(lines[0]):
                break
    elif out["ocr_ok"] and lines is None and "<<<" in text and _find_td1_lines(text) is None:
        # A TD3-like zone is visibly there but the first read did not parse: one more binarisation
        for variant in _mrz_band_variants(bgr)[:1]:
            try:
                t2 = pytesseract.image_to_string(variant, config=TESSERACT_MRZ_CONFIG)
            except Exception:  # noqa: BLE001
                continue
            cand = _find_td3_lines(t2)
            if cand is not None:
                lines, text = cand, t2
    full_text = ""
    if lines is None and not td1_read and _find_td1_lines(text) is None:
        # Pass 2: whole document (driving licence numbered fields / non-MRZ regex parser)
        try:
            full_text = pytesseract.image_to_string(_preprocess_for_ocr(bgr, 2000), config=TESSERACT_TEXT_CONFIG)
            out["ocr_ok"] = True
        except Exception as exc:  # noqa: BLE001
            out["ocr_error"] = f"OCR failure: {exc}"
        lines = _find_td3_lines(full_text)
    out["raw_text"] = (text if lines is not None and not full_text else (full_text or text))[:2000]

    now = _utcnow().date()

    if lines is not None:
        l1, l2 = lines
        is_visa = l1.startswith("V")          # MRV-A visa: same 2x44 layout, no personal-number / composite digit
        out.update({"mrz_found": True, "mrz_type": "MRV-A" if is_visa else "TD3", "mrz_lines": [l1, l2],
                    "parser": "ICAO-9303-MRV-A" if is_visa else "ICAO-9303-TD3"})
        try:
            checker_cls = MRVACodeChecker if is_visa else TD3CodeChecker
            checker = checker_cls(f"{l1}\n{l2}", check_expiry=False)
            valid = bool(checker)
            fields = checker.fields()
            errors = list(checker.report.errors)
        except Exception as exc:  # noqa: BLE001 - malformed OCR string
            valid, fields, errors = False, None, [f"checker error: {exc}"]

        # Independent recomputation of each digit (transparent audit trail)
        doc_f, doc_cd = l2[0:9], l2[9]
        dob_f, dob_cd = l2[13:19], l2[19]
        exp_f, exp_cd = l2[21:27], l2[27]
        opt_f, opt_cd = l2[28:42], l2[42]
        comp_src = l2[0:10] + l2[13:20] + l2[21:43]
        details = {
            "document_number": {"field": doc_f, "found": doc_cd, "expected": icao_check_digit(doc_f)},
            "date_of_birth": {"field": dob_f, "found": dob_cd, "expected": icao_check_digit(dob_f)},
            "expiry_date": {"field": exp_f, "found": exp_cd, "expected": icao_check_digit(exp_f)},
        }
        if not is_visa:
            details["optional_data"] = {"field": opt_f, "found": opt_cd,
                                        "expected": "<" if opt_f.strip("<") == "" and opt_cd == "<" else icao_check_digit(opt_f)}
            details["composite"] = {"field": comp_src, "found": l2[43], "expected": icao_check_digit(comp_src)}
        for k, v in details.items():
            if k == "optional_data" and v["found"] in ("<", "0") and v["field"].strip("<") == "":
                v["valid"] = True
            else:
                v["valid"] = v["found"] == v["expected"]
        out["checksum_details"] = details
        hash_failures = [k for k, v in details.items() if not v["valid"]]
        out["checksum_errors"] = errors or [f"false {k.replace('_', ' ')} hash" for k in hash_failures]
        out["checksum_valid"] = bool(valid and not hash_failures)
        if not out["checksum_valid"]:
            bad = ", ".join(k.replace("_", " ").upper() for k in hash_failures) or "STRUCTURE"
            out["forgery_alert"] = f"FORGERY ALERT: MRZ Checksum Mismatch ({bad})"

        if fields is not None:
            surname = (fields.surname or "").replace("<", " ").strip()
            given = (fields.name or "").replace("<", " ").strip()
            out.update({
                "doc_number": (fields.document_number or doc_f).replace("<", ""),
                "surname": surname or None,
                "given_names": given or None,
                "nationality": (fields.nationality or "").replace("<", "") or None,
                "issuing_state": (fields.country or "").replace("<", "") or None,
                "sex": fields.sex,
                "document_type": fields.document_type,
            })
        else:
            name_part = l1[5:].split("<<", 1)
            out.update({
                "doc_number": doc_f.replace("<", ""),
                "surname": name_part[0].replace("<", " ").strip() or None,
                "given_names": name_part[1].replace("<", " ").strip() if len(name_part) > 1 else None,
                "nationality": l2[10:13].replace("<", "") or None,
                "issuing_state": l1[2:5].replace("<", "") or None,
                "sex": l2[20],
                "document_type": l1[0:2].replace("<", ""),
            })
        dob_d = _yymmdd_to_date(dob_f, "dob")
        exp_d = _yymmdd_to_date(exp_f, "exp")
        out["dob"] = dob_d.isoformat() if dob_d else None
        out["expiry_date"] = exp_d.isoformat() if exp_d else None
        if dob_d is None:
            out["checksum_errors"].append("invalid date of birth")
        if exp_d is None:
            out["checksum_errors"].append("invalid expiry date")
    else:
        # A driving licence has no MRZ, so skip the costly multi-pass TD1 read when the page says so
        dl = parse_driving_licence(full_text or text) if not td1_read else None
        td1 = td1_read or _read_td1(bgr, [text, full_text]) if out["ocr_ok"] and not dl else None
        if td1:
            _apply_td1(out, *td1)
        elif dl:
            out.update({k: v for k, v in dl.items() if k not in ("fields",)})
            out["licence"] = {"categories": dl.get("categories"), "issue_date": dl.get("issue_date"),
                              "number_check": dl.get("checksum_valid")}
            out["parser"] = "DL-NUMBERED-FIELDS"
            out["mrz_found"] = False
            if dl.get("checksum_valid") is False:
                bad = [k.replace("_", " ").upper() for k, v in dl["checksum_details"].items() if not v["valid"]]
                out["forgery_alert"] = f"FORGERY ALERT: Licence number inconsistent ({', '.join(bad)})"
        else:
            # No MRZ on the page: read the printed fields like General Photo ID mode does
            parsed = parse_general_id_text(full_text or text)
            out.update(parsed)
            out["parser"] = "GENERAL-ID-OCR (no MRZ found)"
            out["mrz_found"] = False
            out["fields_found"] = [k for k in ("surname", "dob", "doc_number", "expiry_date") if out.get(k)]
            # Passports and visas always carry an MRZ, so a page that says it is one needs a new photo
            out["mrz_missing"] = bool(re.search(r"PASS\s?PORT|PASSEPORT|\bVISA\b", (full_text or text).upper()))

    if out["mrz_found"] and out["checksum_valid"] is False and (read is None or read["status"] == "unreadable"):
        # Not confirmed by independent reads: keep only the fields whose own check digit holds
        details = out["checksum_details"]
        out.update(mrz_unreadable=True, checksum_valid=None, forgery_alert=None, checksum_errors=[])
        for check, field in (("document_number", "doc_number"), ("date_of_birth", "dob"), ("expiry_date", "expiry_date")):
            if not (details.get(check) or {}).get("valid"):
                out[field] = None
    elif read is not None and out["checksum_valid"] is False and read["status"] == "valid":
        out.update(mrz_unreadable=True, checksum_valid=None, forgery_alert=None, checksum_errors=[])
    if out["checksum_valid"] and full is not None:
        try:
            out["printed_dates"] = page_checks.check_printed_dates(full, out)
        except Exception as exc:  # noqa: BLE001 - an extra check must never break a scan
            out["printed_dates"] = {"checked": [], "mismatches": [], "error": str(exc)}

    if out["expiry_date"]:
        exp_d = date.fromisoformat(out["expiry_date"])
        out["is_expired"] = exp_d < now
        out["days_to_expiry"] = (exp_d - now).days
    if out["dob"]:
        dob_d = date.fromisoformat(out["dob"])
        out["age"] = now.year - dob_d.year - ((now.month, now.day) < (dob_d.month, dob_d.day))
        if dob_d > now:
            out["checksum_errors"].append("date of birth in the future")
    names = [n for n in (out.get("given_names"), out.get("surname")) if n]
    out["full_name"] = " ".join(names) if names else None
    out["gender"] = {"M": "Male", "F": "Female", "X": "Unspecified", "<": "Unspecified"}.get(
        (out.get("sex") or "").upper()) if out.get("sex") else None
    if out.get("mrz_type") == "MRV-A":
        try:
            out["visa"] = extract_visa_fields(bgr, out)
        except Exception as exc:  # noqa: BLE001 - printed visa fields are informative only
            out["visa"] = {"error": f"visa field OCR failed: {exc}"}
    return out


# =========================================================================== #
# LAYER 2 (General Photo ID mode) - printed-field OCR, no MRZ required
# =========================================================================== #
# Ordered: the first pattern that matches wins. Labelled numbers beat bare patterns.
_GENERAL_NUMBER_PATTERNS = (
    ("LABELLED", re.compile(
        r"(?:\bID|\bCARD|\bDOC(?:UMENT)?|\bLICEN[CS]E|\bDL|\bUSN|\bROLL|\bREG(?:ISTRATION)?|\bENROL+MENT|"
        r"\bEMP(?:LOYEE)?|\bSTUDENT|\bPAN|\bAADHAAR|\bPERMANENT\s+ACCOUNT)\s*(?:NO\.?|NUMBER|NUM|#|N[O°º])?\s*"
        r"[:.#/-]?\s*([A-Z0-9][A-Z0-9 /-]{3,20}[A-Z0-9])")),
    ("PAN", re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b")),                              # Indian PAN
    ("IN-DL", re.compile(r"\b([A-Z]{2}[- ]?\d{2}[- ]?(?:19|20)\d{2}[- ]?\d{7})\b")),  # Indian DL (Sarathi)
    ("AADHAAR", re.compile(r"\b(\d{4}\s\d{4}\s\d{4})\b")),
    ("USN", re.compile(r"\b(\d[A-Z]{2}\d{2}[A-Z]{2,3}\d{3})\b")),                    # VTU university number
    ("GENERIC", re.compile(r"\b([A-Z]{1,3}\d{5,12}|\d{8,14})\b")),
)
_GENERAL_EXPIRY_LABELS = (r"VALID\s*(?:THRU|THROUGH|TILL|UNTIL|UPTO|UP\s*TO|TO)|VALIDITY(?:\s*\(NT\))?|"
                          r"EXPIR[YE]S?|EXP(?:\.|\b)|DATE\s+OF\s+EXPIRY")
_GENERAL_DOB_LABELS = r"DATE\s+OF\s+BIRTH|\bD\.?O\.?B\.?|\bBIRTH|\bBORN|YEAR\s+OF\s+BIRTH"
_NAME_STOPWORDS = {"GOVERNMENT", "INDIA", "REPUBLIC", "DEPARTMENT", "INCOME", "TAX", "CARD", "IDENTITY",
                   "UNIVERSITY", "INSTITUTE", "COLLEGE", "TECHNOLOGY", "LICENCE", "LICENSE", "DRIVING",
                   "STUDENT", "PERMANENT", "ACCOUNT", "NUMBER", "SIGNATURE", "VALID", "FATHER", "ADDRESS"}


def _labelled_date(lines: List[str], labels: str) -> Optional[date]:
    for idx, l in enumerate(lines):
        if re.search(labels, l):
            tail = re.split(labels, l, maxsplit=1)[-1]
            m = re.search(_DATE_TOKEN, tail)
            if not m and idx + 1 < len(lines):
                m = re.search(_DATE_TOKEN, lines[idx + 1])
            if m:
                d = _parse_any_date(m.group(1))
                if d:
                    return d
    return None


def parse_general_id_text(text: str) -> Dict[str, Any]:
    """
    Flexible field extraction for printed photo IDs without an MRZ (driving licences,
    college / employee IDs, PAN-style cards). Only clearly labelled dates are used for
    the expiry, so an issue date can never be mistaken for one.
    """
    up = (text or "").upper()
    lines = [re.sub(r"\s+", " ", l).strip() for l in up.splitlines() if l.strip()]
    base = _regex_fallback_parse(text or "")
    out: Dict[str, Any] = {"doc_number": None, "number_format": None, "surname": base.get("surname"),
                           "given_names": base.get("given_names"), "nationality": base.get("nationality"),
                           "dob": None, "expiry_date": None, "document_type": "PHOTO_ID"}
    if re.search(r"DRIVING|LICEN[CS]E|\bDL\b", up):
        out["document_type"] = "DRIVING_LICENCE"
    elif re.search(r"INCOME\s*TAX|PERMANENT\s*ACCOUNT", up):
        out["document_type"] = "PAN_CARD"
    elif re.search(r"STUDENT|COLLEGE|UNIVERSITY|INSTITUTE|\bUSN\b|ROLL", up):
        out["document_type"] = "COLLEGE_ID"
    elif re.search(r"EMPLOYEE|STAFF", up):
        out["document_type"] = "EMPLOYEE_ID"

    for fmt, pat in _GENERAL_NUMBER_PATTERNS:
        for l in lines:
            m = pat.search(l)
            if not m:
                continue
            cand = re.sub(r"[ /-]", "", m.group(1))
            if 5 <= len(cand) <= 16 and re.search(r"\d", cand) and not re.fullmatch(r"(19|20)\d{6}", cand):
                if _parse_any_date(m.group(1)):
                    continue                      # a date, not a number
                out["doc_number"], out["number_format"] = cand, fmt
                break
        if out["doc_number"]:
            break

    dob = _labelled_date(lines, _GENERAL_DOB_LABELS)
    exp = _labelled_date(lines, _GENERAL_EXPIRY_LABELS)
    if dob is None:
        dob = _parse_any_date(base["dob"]) if base.get("dob") else None
        if dob is not None and exp is not None and dob >= exp:
            dob = None
    out["dob"] = dob.isoformat() if dob else None
    out["expiry_date"] = exp.isoformat() if exp else None

    if not out["surname"] and not out["given_names"]:
        for idx, l in enumerate(lines):
            m = re.match(r"^(?:FULL\s*)?NAME\s*[:./-]?\s*([A-Z][A-Z .']{2,60})?$", l)
            if m:
                val = (m.group(1) or (lines[idx + 1] if idx + 1 < len(lines) else "")).strip()
                val = re.sub(r"[^A-Z .']", "", val).strip()
                words = [w for w in val.split() if w not in _NAME_STOPWORDS]
                if words:
                    out["surname"] = words[-1]
                    out["given_names"] = " ".join(words[:-1]) or None
                    break
    return out


def extract_general_id_fields(image_path: ImageSource) -> Dict[str, Any]:
    """
    General Photo ID mode: one fast full-page OCR pass (--oem 1 --psm 6) over the printed
    card, then flexible field extraction. A missing MRZ is expected here, never penalised.
    A second OCR pass (plain greyscale) runs only if the first returned no text at all.
    The Utopia specimen driving licence keeps its licence-number check digit.
    """
    bgr = _load_bgr(image_path)
    out: Dict[str, Any] = {
        "mode": "general", "mrz_found": False, "mrz_type": None, "mrz_lines": [], "checksum_valid": None,
        "checksum_details": {}, "checksum_errors": [], "forgery_alert": None,
        "doc_number": None, "surname": None, "given_names": None, "full_name": None,
        "nationality": None, "issuing_state": None, "sex": None, "dob": None, "expiry_date": None,
        "is_expired": None, "days_to_expiry": None, "document_type": None,
        "parser": "GENERAL-ID-OCR", "ocr_ok": False, "raw_text": "",
    }
    text = ""
    try:
        text = pytesseract.image_to_string(_preprocess_for_ocr(bgr, 2000), config=TESSERACT_TEXT_CONFIG)
        out["ocr_ok"] = True
        if not text.strip():
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray, config=TESSERACT_TEXT_CONFIG)
    except pytesseract.TesseractNotFoundError:
        out["ocr_error"] = "Tesseract binary not installed on server"
        return out
    except Exception as exc:  # noqa: BLE001
        out["ocr_error"] = f"OCR failure: {exc}"
        return out
    out["raw_text"] = text[:2000]

    dl = parse_driving_licence(text)
    if dl:
        out.update({k: v for k, v in dl.items() if k != "fields"})
        out["licence"] = {"categories": dl.get("categories"), "issue_date": dl.get("issue_date"),
                          "number_check": dl.get("checksum_valid")}
        out["parser"] = "GENERAL-ID-OCR+DL-NUMBER-CHECK"
        out["mrz_found"] = False
        if dl.get("checksum_valid") is False:
            bad = [k.replace("_", " ").upper() for k, v in dl["checksum_details"].items() if not v["valid"]]
            out["forgery_alert"] = f"FORGERY ALERT: Licence number inconsistent ({', '.join(bad)})"
    else:
        out.update(parse_general_id_text(text))

    now = _utcnow().date()
    if out.get("expiry_date"):
        exp_d = date.fromisoformat(out["expiry_date"])
        out["is_expired"] = exp_d < now
        out["days_to_expiry"] = (exp_d - now).days
    if out.get("dob"):
        dob_d = date.fromisoformat(out["dob"])
        out["age"] = now.year - dob_d.year - ((now.month, now.day) < (dob_d.month, dob_d.day))
        if dob_d > now:
            out["checksum_errors"].append("date of birth in the future")
    names = [n for n in (out.get("given_names"), out.get("surname")) if n]
    out["full_name"] = " ".join(names) if names else None
    out["gender"] = {"M": "Male", "F": "Female", "X": "Unspecified"}.get((out.get("sex") or "").upper())
    out["fields_found"] = [k for k in ("full_name", "dob", "doc_number", "expiry_date") if out.get(k)]
    return out


# =========================================================================== #
# LAYER 3 - BIOMETRIC FACE VERIFICATION
# =========================================================================== #
def _detect_face_box(bgr: np.ndarray, is_document: bool) -> Tuple[Tuple[int, int, int, int], str]:
    """
    Haar-cascade face localisation with an ensemble of cascades and scales.
    Documents are searched in the ICAO portrait zone first (left side of a
    TD3 data page). Falls back to a centred crop when nothing is found.
    """
    H, W = bgr.shape[:2]
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    search_regions: List[Tuple[int, int, int, int, str]] = []
    if is_document:
        search_regions.append((0, int(H * 0.10), int(W * 0.45), int(H * 0.82), "portrait-zone"))
    search_regions.append((0, 0, W, H, "full-frame"))

    for (rx, ry, rw, rh, zone) in search_regions:
        roi = gray_full[ry:ry + rh, rx:rx + rw]
        if roi.size == 0:
            continue
        for ci, cascade in enumerate(_FACE_CASCADES):
            for target in (320, 240, 480):
                s = target / float(max(roi.shape[1], 1))
                small = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else roi.copy()
                s = small.shape[1] / float(roi.shape[1])
                small = cv2.equalizeHist(small)
                min_side = int(min(small.shape[:2]) * (0.22 if zone == "portrait-zone" else 0.25))
                faces = cascade.detectMultiScale(small, scaleFactor=1.05, minNeighbors=4,
                                                 minSize=(max(min_side, 24), max(min_side, 24)))
                if len(faces):
                    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                    box = (int(rx + fx / s), int(ry + fy / s), int(fw / s), int(fh / s))
                    return box, f"haar[{ci}]@{zone}"

    # Graceful fallback: centred crop (or ICAO portrait zone for documents)
    if is_document:
        side = int(min(W * 0.26, H * 0.45))
        return (int(W * 0.18 - side / 2), int(H * 0.50 - side / 2), side, side), "fallback-portrait-zone"
    side = int(min(W, H) * 0.60)
    return (int((W - side) / 2), int((H - side) / 2 - H * 0.05), side, side), "fallback-center-crop"


def _align_face(gray: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, bool]:
    """Eye-based alignment (rotation + interocular scale normalisation) inside the face box."""
    x, y, w, h = box
    H, W = gray.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    face = gray[y0:y1, x0:x1]
    if face.size == 0:
        face = gray
        x0, y0 = 0, 0
    aligned = False

    if _EYE_CASCADE is not None and face.shape[0] > 40:
        upper = face[: int(face.shape[0] * 0.58), :]
        s = 200.0 / max(upper.shape[1], 1)
        up_s = cv2.resize(upper, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else upper
        s = up_s.shape[1] / float(upper.shape[1])
        eyes = _EYE_CASCADE.detectMultiScale(cv2.equalizeHist(up_s), 1.05, 3,
                                             minSize=(int(up_s.shape[1] * 0.10),) * 2,
                                             maxSize=(int(up_s.shape[1] * 0.40),) * 2)
        fw = face.shape[1]
        left = [e for e in eyes if (e[0] + e[2] / 2) / s < fw * 0.5]
        right = [e for e in eyes if (e[0] + e[2] / 2) / s >= fw * 0.5]
        if left and right:
            le = max(left, key=lambda e: e[2] * e[3])
            re_ = max(right, key=lambda e: e[2] * e[3])
            lc = ((le[0] + le[2] / 2) / s + x0, (le[1] + le[3] / 2) / s + y0)
            rc = ((re_[0] + re_[2] / 2) / s + x0, (re_[1] + re_[3] / 2) / s + y0)
            iod = float(np.hypot(rc[0] - lc[0], rc[1] - lc[1]))
            if 0.25 * w < iod < 0.75 * w and abs(rc[1] - lc[1]) < 0.25 * iod:
                angle = float(np.degrees(np.arctan2(rc[1] - lc[1], rc[0] - lc[0])))
                mid = ((lc[0] + rc[0]) / 2.0, (lc[1] + rc[1]) / 2.0)
                out_size = FACE_DESCRIPTOR_SIZE
                scale = (out_size * 0.46) / iod
                M = cv2.getRotationMatrix2D(mid, angle, scale)
                M[0, 2] += out_size * 0.5 - mid[0]
                M[1, 2] += out_size * 0.36 - mid[1]
                face_al = cv2.warpAffine(gray, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
                return face_al, True

    # No eye pair: fall back to the inner-face crop of the Haar box
    return _box_face(gray, box), aligned


def _box_face(gray: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    """Inner-face crop of the Haar box (drops hair/background margins), resized to the descriptor size."""
    x, y, w, h = box
    H, W = gray.shape[:2]
    face = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
    if face.size == 0:
        face = gray
    fh, fw = face.shape[:2]
    inner = face[int(fh * 0.12): int(fh * 0.95), int(fw * 0.12): int(fw * 0.88)]
    if inner.size == 0:
        inner = face
    return cv2.resize(inner, (FACE_DESCRIPTOR_SIZE, FACE_DESCRIPTOR_SIZE), interpolation=cv2.INTER_AREA)


def _lbp_riu2(img: np.ndarray, radius: int) -> np.ndarray:
    """Rotation-invariant uniform LBP (P=8) codes in [0, 9]."""
    img = img.astype(np.int16)
    r = radius
    c = img[r:-r, r:-r]
    offsets = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    bits = []
    H, W = img.shape
    for dy, dx in offsets:
        nb = img[r + dy:H - r + dy, r + dx:W - r + dx]
        bits.append((nb >= c).astype(np.uint8))
    bits_arr = np.stack(bits, axis=0)
    ones = bits_arr.sum(axis=0)
    transitions = np.zeros_like(ones)
    for i in range(8):
        transitions += (bits_arr[i] != bits_arr[(i + 1) % 8]).astype(np.uint8)
    return np.where(transitions <= 2, ones, 9).astype(np.uint8)


def _face_signature(face: np.ndarray) -> np.ndarray:
    """
    128-D biometric descriptor:
      80 = multi-scale LBP (radius 1 & 2) x 2x2 spatial grid x 10 riu2 bins
      48 = 8x6 normalised grayscale structural embedding
    Each part is mean-centred and L2-normalised, then weighted (15% / 85%) and concatenated,
    so the cosine of two signatures is a weighted blend of texture and structure agreement.
    """
    f = cv2.resize(face, (FACE_DESCRIPTOR_SIZE, FACE_DESCRIPTOR_SIZE), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    f = clahe.apply(f)
    f = cv2.GaussianBlur(f, (3, 3), 0)

    lbp_feats: List[np.ndarray] = []
    for radius in (1, 2):
        codes = _lbp_riu2(f, radius)
        ch, cw = codes.shape
        for gy in range(2):
            for gx in range(2):
                cell = codes[gy * ch // 2:(gy + 1) * ch // 2, gx * cw // 2:(gx + 1) * cw // 2]
                hist = np.bincount(cell.ravel(), minlength=10).astype(np.float32)
                hist /= max(hist.sum(), 1.0)
                lbp_feats.append(np.sqrt(hist))      # Hellinger mapping
    lbp_vec = np.concatenate(lbp_feats)               # 80

    struct = cv2.resize(f, (6, 8), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()  # 48

    def center_unit(v: np.ndarray) -> np.ndarray:
        v = v - v.mean()
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else v

    sig = np.concatenate([np.sqrt(LBP_WEIGHT) * center_unit(lbp_vec),
                          np.sqrt(1.0 - LBP_WEIGHT) * center_unit(struct)])
    n = float(np.linalg.norm(sig))
    return (sig / n if n > 1e-9 else sig).astype(np.float32)


def cosine_similarity(a: List[float] | np.ndarray, b: List[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).ravel()
    vb = np.asarray(b, dtype=np.float32).ravel()
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _sface_embed(bgr: np.ndarray, is_document: bool) -> Optional[Dict[str, Any]]:
    """YuNet detection (+5 landmarks) -> SFace alignment -> 128-D L2-normalised embedding."""
    if _YUNET is None or _SFACE is None:
        return None
    H, W = bgr.shape[:2]
    scale = min(1.0, 1280.0 / max(H, W))
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    h, w = img.shape[:2]
    _YUNET.setInputSize((w, h))
    _, faces = _YUNET.detect(img)
    if faces is None or len(faces) == 0:
        return None
    # The document portrait (or the selfie face) is the largest face; ghost images are smaller.
    face = max(faces, key=lambda f: float(f[2] * f[3]))
    aligned = _SFACE.alignCrop(img, face)
    emb = _SFACE.feature(aligned).astype(np.float32).ravel()
    n = float(np.linalg.norm(emb))
    emb = emb / n if n > 1e-9 else emb
    box = [int(v / scale) for v in face[:4]]
    return {"signature": emb, "box": box, "method": "yunet+sface", "eye_aligned": True,
            "detected": True, "detector_score": round(float(face[14]), 3)}


def extract_face_signature(image_path: str, is_document: bool) -> Dict[str, Any]:
    bgr = _load_bgr(image_path)
    max_side = 1400
    if max(bgr.shape[:2]) > max_side:
        s = max_side / float(max(bgr.shape[:2]))
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dnn = _sface_embed(bgr, is_document)
    if dnn is not None:
        dnn["engine"] = "sface"
        return dnn
    box, method = _detect_face_box(bgr, is_document)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face, aligned = _align_face(gray, box)
    # "signature" always uses the same geometry (inner Haar box) so any two images are
    # comparable; the eye-aligned signature is only compared when BOTH images have one.
    sig = _face_signature(_box_face(gray, box))
    return {
        "signature": sig,
        "signature_aligned": _face_signature(face) if aligned else None,
        "box": [int(v) for v in box],
        "method": method,
        "eye_aligned": aligned,
        "detected": method.startswith("haar"),
        "engine": "lbp",
    }


def verify_biometric_face(doc_image_path: str, selfie_image_path: str) -> Dict[str, Any]:
    """Compare the document portrait against the live selfie (cosine similarity of embeddings)."""
    doc = extract_face_signature(doc_image_path, is_document=True)
    live = extract_face_signature(selfie_image_path, is_document=False)

    if doc["engine"] != live["engine"]:
        # One side had no detectable face for the DNN: compare both with the fallback descriptor.
        def _lbp(path: str, is_doc: bool) -> Dict[str, Any]:
            bgr = _load_bgr(path)
            box, method = _detect_face_box(bgr, is_doc)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            face, aligned = _align_face(gray, box)
            return {"signature": _face_signature(_box_face(gray, box)),
                    "signature_aligned": _face_signature(face) if aligned else None,
                    "box": [int(v) for v in box], "method": method, "eye_aligned": aligned,
                    "detected": method.startswith("haar"), "engine": "lbp"}
        doc = doc if doc["engine"] == "lbp" else _lbp(doc_image_path, True)
        live = live if live["engine"] == "lbp" else _lbp(selfie_image_path, False)

    engine = doc["engine"]
    sim = cosine_similarity(doc["signature"], live["signature"])
    mode = "sface-embedding" if engine == "sface" else "face-box"
    if engine == "lbp" and doc.get("signature_aligned") is not None and live.get("signature_aligned") is not None:
        sim_aligned = cosine_similarity(doc["signature_aligned"], live["signature_aligned"])
        if sim_aligned > sim:
            sim, mode = sim_aligned, "eye-aligned"

    if engine == "sface":
        match_t, review_t = SFACE_MATCH_THRESHOLD, SFACE_REVIEW_THRESHOLD
        model = "OpenCV DNN: YuNet detector + SFace 128-D embedding (ONNX)"
    else:
        match_t, review_t = FACE_MATCH_THRESHOLD, FACE_REVIEW_THRESHOLD
        model = "Haar cascade + LBP/structure descriptor (fallback)"
    confidence = float(np.clip((sim - review_t) / max(1.0 - review_t, 1e-6), 0.0, 1.0) * 100.0)
    matched = sim >= match_t
    if matched:
        status = "MATCH"
    elif sim >= review_t:
        status = "INCONCLUSIVE"
    else:
        status = "MISMATCH"
    return {
        "face_matched": bool(matched),
        "status": status,
        "similarity": round(sim, 4),
        "confidence": round(confidence, 2),
        "threshold": match_t,
        "review_threshold": review_t,
        "comparison_mode": mode,
        "engine": engine,
        "model": model,
        "face_signature": [round(float(v), 6) for v in live["signature"]],
        "document_face_signature": [round(float(v), 6) for v in doc["signature"]],
        "document_face": {"box": doc["box"], "method": doc["method"], "eye_aligned": doc["eye_aligned"],
                          "detected": doc["detected"]},
        "selfie_face": {"box": live["box"], "method": live["method"], "eye_aligned": live["eye_aligned"],
                        "detected": live["detected"]},
    }


# =========================================================================== #
# LAYER 4 - RISK AGGREGATION
# =========================================================================== #
VERDICT_CLEAR = "CLEAR — VERIFIED PASSENGER"
VERDICT_FLAG = "FLAG — SECONDARY MANUAL INSPECTION"
VERDICT_REJECT = "REJECT — SECURITY ALERT"


def _flag(code: str, severity: str, title: str, detail: str, penalty: int, layer: str) -> Dict[str, Any]:
    return {"code": code, "severity": severity, "title": title, "detail": detail,
            "penalty": int(penalty), "layer": layer}


def check_portrait(alignment: Dict[str, Any], bio: Dict[str, Any], uploaded: np.ndarray) -> Dict[str, Any]:
    """Was the photo on the document replaced? Compares it with the ghost portrait and with the
    grain of the page (see page_checks). Needs the face box found by the biometric layer."""
    out: Dict[str, Any] = {"ghost": {"found": False}, "noise": {"checked": False}}
    face = bio.get("document_face") or {}
    page, small = alignment.get("image_full"), alignment.get("image")
    if not face.get("detected") or bio.get("engine") != "sface" or page is None or small is None:
        return out
    scale = page.shape[1] / float(small.shape[1])
    box = [v * scale for v in face["box"]]
    out["ghost"] = page_checks.check_ghost_portrait(page, box, _YUNET_GHOST, _SFACE)
    if not alignment.get("applied"):             # straightening smooths the grain away
        out["noise"] = page_checks.check_photo_noise(uploaded, box)
        out["patch"] = page_checks.find_pasted_patch(uploaded, box)
    return out


def compute_risk_verdict(
    ela: Dict[str, Any],
    mrz: Dict[str, Any],
    bio: Dict[str, Any],
    blacklist_hit: Optional[Dict[str, Any]] = None,
    duplicate_hits: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    liveness: Optional[Dict[str, Any]] = None,
    doc_mode: str = "passport",
    portrait: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    doc_mode "passport": full ICAO 9303 rules (MRZ check digits, expiry = CRITICAL).
    doc_mode "general" : printed photo IDs (DL / college ID / PAN). A missing MRZ is
    expected and never penalised; an expired card is a HIGH finding (re-check), not a
    forgery. A passport-mode scan where no MRZ is present is scored the same way.

    Aggregate every layer into a 0-100 trust score, itemised flags and verdict.

      CLEAR  : score >= 75 and no CRITICAL flags
      FLAG   : score 45-74 (and no CRITICAL flags)
      REJECT : score < 45, or any blacklist / forgery / biometric-mismatch /
               multiple-identity / expired-document alert, a large localized
               ELA splice, or metadata naming a photo editor (CRITICAL).
               An expired travel document cannot cross a checkpoint.
    """
    flags: List[Dict[str, Any]] = []
    duplicate_hits = duplicate_hits or []

    # ---- Layer 1: ELA ----
    if ela.get("tampered"):
        strong = bool(ela.get("critical_splice", int(ela.get("largest_flagged_cluster_blocks", 0))
                                                     >= ELA_CRITICAL_CLUSTER_BLOCKS))
        flags.append(_flag("ELA_TAMPERING", "CRITICAL" if strong else "HIGH", "ELA TAMPERING DETECTED",
                           f"{len(ela.get('suspicious_regions', []))} spliced region(s) with inconsistent JPEG "
                           f"compression ({ela.get('anomaly_percent', 0):.2f}% of textured area).", 30, "ELA"))
    elif ela.get("anomaly_percent", 0) > 0.2:
        flags.append(_flag("ELA_MINOR_ANOMALY", "LOW", "Minor compression anomaly",
                           f"{ela.get('anomaly_percent', 0):.2f}% of blocks deviate from the baseline.", 5, "ELA"))
    if ela.get("note"):
        flags.append(_flag("ELA_LIMITED", "INFO", "ELA reliability reduced", ela["note"], 0, "ELA"))

    # Metadata (part of tampering detection). Supporting evidence only: an edit history
    # is suspicious on an ID scan, but a stripped or missing EXIF block is normal.
    meta = metadata or {}
    if meta.get("editing_software"):
        # An identity-document image must come straight from a scanner or camera; a file
        # last saved by a photo editor is treated as metadata tampering.
        flags.append(_flag("EXIF_EDITING_SOFTWARE", "CRITICAL", "METADATA TAMPER",
                           f"Image metadata names {', '.join(meta['editing_software'])}"
                           f" ({meta.get('software') or meta.get('creator_tool') or 'software tag'})"
                           + (f", saved {meta.get('modified')} after capture at {meta.get('created')}"
                              if meta.get("timestamp_mismatch") else "") + ".", 35, "ELA"))
    elif meta.get("timestamp_mismatch"):
        flags.append(_flag("EXIF_MODIFIED", "LOW", "Modified after capture",
                           f"File was modified {meta.get('modified')} after capture at {meta.get('created')}.", 5, "ELA"))

    visa = mrz.get("visa") or {}
    if visa.get("entry_status") == "NOT YET VALID":
        flags.append(_flag("VISA_NOT_YET_VALID", "MEDIUM", "Visa not yet valid",
                           f"The visa is only valid for entry from {visa.get('valid_from')}.", 20, "MRZ"))

    live = liveness or {}
    if live.get("status") in ("FAIL", "INVALID"):
        flags.append(_flag("LIVENESS_WARNING", "HIGH", "LIVENESS / SPOOF WARNING",
                           "No natural movement between webcam frames "
                           f"({live.get('motion_percent', 0)}% of the face area moved, "
                           f"{live.get('threshold_percent', 1.5)}% needed): possible printed photo or screen.",
                           30, "BIOMETRIC"))

    # ---- Layer 2: MRZ ----
    general = doc_mode == "general" or (not mrz.get("mrz_found") and mrz.get("document_type") != "DL")
    if mrz.get("ocr_error") and not mrz.get("ocr_ok"):
        flags.append(_flag("OCR_FAILURE", "HIGH", "Document unreadable", mrz["ocr_error"], 30, "MRZ"))
    if mrz.get("document_type") == "DL" and mrz.get("checksum_valid") is False:
        flags.append(_flag("LICENCE_NUMBER_MISMATCH", "CRITICAL", "LICENCE NUMBER INCONSISTENT",
                           mrz.get("forgery_alert") or "Licence number does not match the holder's details.",
                           45, "MRZ"))
    elif mrz.get("document_type") == "DL" and doc_mode == "general":
        pass                                   # licence number verified above; unreadable is not penalised here
    elif general:
        if mrz.get("doc_number"):
            flags.append(_flag("GENERAL_ID_FIELDS", "INFO", "Printed ID fields read",
                               "General photo ID: no machine-readable zone expected; fields were read from the "
                               "printed card" + (f" ({', '.join(mrz.get('fields_found') or [])})"
                                                 if mrz.get("fields_found") else "") + ".", 0, "MRZ"))
        elif mrz.get("ocr_ok"):
            flags.append(_flag("ID_NUMBER_NOT_READ", "LOW", "ID number not read",
                               "The printed ID number could not be read; authenticity was judged on image quality, "
                               "tamper forensics, face match and watchlist.", 5, "MRZ"))
    elif mrz.get("mrz_found"):
        if mrz.get("mrz_unreadable"):
            flags.append(_flag("MRZ_UNREADABLE", "HIGH", "Machine-readable zone not readable",
                               "Several reads of the two or three code lines did not agree, so their check digits "
                               "could not be verified. Take a sharper, straighter photo.", 30, "MRZ"))
        if mrz.get("checksum_valid") is False:
            flags.append(_flag("MRZ_CHECKSUM_FAILURE", "CRITICAL", "MRZ CHECKSUM FAILURE",
                               mrz.get("forgery_alert") or "FORGERY ALERT: MRZ Checksum Mismatch", 45, "MRZ"))
    elif mrz.get("document_type") == "DL":
        # Driving licences carry no MRZ; the licence number's own encoding and check digit are verified
        if mrz.get("checksum_valid") is None:
            flags.append(_flag("NO_MRZ", "MEDIUM", "Licence number not verifiable",
                               "The licence number could not be read in full, so its check digit was not verified.",
                               15, "MRZ"))

    if mrz.get("mrz_missing") and doc_mode != "general":
        flags.append(_flag("MRZ_MISSING", "HIGH", "Machine-readable zone not found",
                           "Every passport and visa has code lines at the bottom of the page; none could be read here. "
                           "Take a photo of the whole page.", 30, "MRZ"))
    for m in (mrz.get("printed_dates") or {}).get("mismatches", []):
        flags.append(_flag("PRINTED_DATE_MISMATCH", "CRITICAL", "PRINTED DATE DOES NOT MATCH MRZ",
                           f"The {m['title']} is printed as {m['printed']}, but the machine-readable zone says "
                           f"{m['mrz']}.", 45, "MRZ"))

    ghost, noise = (portrait or {}).get("ghost") or {}, (portrait or {}).get("noise") or {}
    if ghost.get("status") == "MISMATCH":
        flags.append(_flag("GHOST_PORTRAIT_MISMATCH", "CRITICAL", "PHOTO SUBSTITUTION",
                           "The main photo and the small ghost portrait on the same page show different faces "
                           f"(similarity {ghost.get('similarity')}).", 50, "BIOMETRIC"))
    elif ghost.get("status") == "DOUBT":
        flags.append(_flag("GHOST_PORTRAIT_DOUBT", "HIGH", "Ghost portrait unclear",
                           "The small ghost portrait does not clearly show the same face as the main photo "
                           f"(similarity {ghost.get('similarity')}).", 30, "BIOMETRIC"))
    if noise.get("status") in ("MISMATCH", "DOUBT"):
        sure = noise["status"] == "MISMATCH"
        flags.append(_flag("PHOTO_NOISE_MISMATCH", "CRITICAL" if sure else "HIGH",
                           "PHOTO PASTED IN" if sure else "Photo grain differs from the page",
                           f"The photo has {noise.get('ratio')} times the grain of the paper around it; "
                           "one scan has one level of grain.", 40 if sure else 30, "ELA"))

    patch = (portrait or {}).get("patch") or {}
    if patch.get("status") in ("MISMATCH", "DOUBT"):
        sure = patch["status"] == "MISMATCH"
        flags.append(_flag("PASTED_PATCH", "CRITICAL" if sure else "HIGH",
                           "AREA PASTED IN FROM ANOTHER PICTURE" if sure else "Grain differs in one area",
                           f"One area of the page ({100 * patch.get('page_share', 0):.1f}% of it) has "
                           f"{patch.get('ratio')} times the grain of the paper around it.", 40 if sure else 30, "ELA"))

    if mrz.get("is_expired") and general:
        flags.append(_flag("EXPIRED_ID", "HIGH", "ID card past its validity date",
                           f"Valid-thru date {mrz.get('expiry_date')} has passed "
                           f"({abs(mrz.get('days_to_expiry') or 0)} days ago); the card needs renewal.", 30, "MRZ"))
    elif mrz.get("is_expired"):
        flags.append(_flag("EXPIRED_DOCUMENT", "CRITICAL", "EXPIRED DOCUMENT",
                           f"Document expired on {mrz.get('expiry_date')} "
                           f"({abs(mrz.get('days_to_expiry') or 0)} days ago).", 35, "MRZ"))
    elif mrz.get("days_to_expiry") is not None and mrz["days_to_expiry"] < 180:
        flags.append(_flag("EXPIRING_SOON", "LOW", "Document expires within 6 months",
                           f"Expires {mrz.get('expiry_date')}; many states require 6 months validity.", 5, "MRZ"))
    for err in mrz.get("checksum_errors", []):
        if err in ("date of birth in the future", "invalid date of birth", "invalid expiry date"):
            flags.append(_flag("DATE_ANOMALY", "HIGH", "Impossible date in document", err, 25, "MRZ"))

    # ---- Watchlist ----
    if blacklist_hit:
        flags.append(_flag("WATCHLIST_HIT", "CRITICAL",
                           blacklist_hit.get("reason", "WATCHLIST MATCH").split(" - ")[0].upper(),
                           f"Document {blacklist_hit.get('doc_number')} listed: {blacklist_hit.get('reason')} "
                           f"[{blacklist_hit.get('alert_level')}] since {blacklist_hit.get('flagged_date')}.",
                           60, "DATABASE"))

    # ---- Layer 3: biometrics ----
    status = bio.get("status")
    if status == "MISMATCH":
        flags.append(_flag("BIOMETRIC_MISMATCH", "CRITICAL", "BIOMETRIC MISMATCH",
                           f"Live face does not match document portrait (similarity {bio.get('similarity')}, "
                           f"threshold {bio.get('threshold')}).", 50, "BIOMETRIC"))
    elif status == "INCONCLUSIVE":
        flags.append(_flag("BIOMETRIC_INCONCLUSIVE", "MEDIUM", "Biometric match inconclusive",
                           f"Similarity {bio.get('similarity')} is below the auto-clear threshold.", 30, "BIOMETRIC"))
    if not bio.get("document_face", {}).get("detected", True):
        flags.append(_flag("DOC_FACE_FALLBACK", "LOW", "Portrait not auto-detected",
                           "Used ICAO portrait-zone fallback crop.", 5, "BIOMETRIC"))
    if not bio.get("selfie_face", {}).get("detected", True):
        flags.append(_flag("SELFIE_FACE_FALLBACK", "LOW", "Live face not auto-detected",
                           "Used centre-crop fallback; ask traveller to face the camera.", 5, "BIOMETRIC"))

    # ---- Multiple identities ----
    if duplicate_hits:
        top = duplicate_hits[0]
        others = ", ".join(sorted({d["doc_number"] for d in duplicate_hits}))
        flags.append(_flag("MULTIPLE_IDENTITIES", "CRITICAL", "MULTIPLE IDENTITY ALERT",
                           f"Same face previously presented with document(s) {others} "
                           f"(similarity {top.get('similarity')}).", 55, "DATABASE"))

    penalty = sum(f["penalty"] for f in flags)
    score = int(max(0, min(100, 100 - penalty)))
    critical = [f for f in flags if f["severity"] == "CRITICAL"]

    if critical or score < 45:
        verdict, code = VERDICT_REJECT, "REJECT"
    elif score >= 75:
        verdict, code = VERDICT_CLEAR, "CLEAR"
    else:
        verdict, code = VERDICT_FLAG, "FLAG"

    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
    flags.sort(key=lambda f: (order.get(f["severity"], 9), -f["penalty"]))
    return {
        "trust_score": score,
        "verdict": verdict,
        "verdict_code": code,
        "critical_count": len(critical),
        "flags": flags,
    }
