"""
VeriBorder AI - FastAPI service
===============================

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000

Render (free tier) start command:
    docker (see Dockerfile / render.yaml), listening on port 10000

Endpoints
---------
GET    /, /scanner, ... the web app, one address per page (static/index.html, pages.py)
GET    /robots.txt, /sitemap.xml, /sw.js, /manifest.webmanifest   search engines and phone install
POST   /api/screen     run the screening pipeline on document_image + live_selfie
                       (form fields: doc_mode=passport|general, privacy_mode=true|false, liveness)
GET    /api/logs       recent scan history + live terminal metrics
DELETE /api/logs       clear scan history (demo reset)
GET    /api/blacklist  active watchlist entries (alias: GET /api/watchlist)
POST   /api/watchlist  add a document number + reason to the watchlist
DELETE /api/watchlist/{doc_number}  remove a watchlist entry
GET    /api/health     liveness probe
GET    /api/report/{id} on-demand PDF report of a recent verification
GET    /api/samples    the twelve test cases (5 genuine, 7 threats) for the "Load Test Sample" menu
GET    /samples/...    specimen test documents (generated at build, or on startup if missing)
"""

from __future__ import annotations

import ctypes
import gc
import io
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartParser
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import database
import pages
import verifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.environ.get("VERIBORDER_UPLOADS", os.path.join(BASE_DIR, "uploads"))
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_docs")
MAX_UPLOAD_BYTES = int(os.environ.get("VERIBORDER_MAX_UPLOAD_MB", "12")) * 1024 * 1024
MAX_STORED_UPLOADS = int(os.environ.get("VERIBORDER_MAX_STORED_UPLOADS", "300"))
DUPLICATE_FACE_THRESHOLD = float(os.environ.get("VERIBORDER_DUPLICATE_THRESHOLD", "0.82"))          # LBP fallback
DUPLICATE_FACE_THRESHOLD_SFACE = float(os.environ.get("VERIBORDER_DUPLICATE_THRESHOLD_SFACE", "0.60"))
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"}
FORMAT_EXT = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}

# The five "Load Test Sample" cases offered by the web UI
def _load_sample_cases() -> tuple:
    """Menu entries come from the generator's case list. They only tell the UI which two
    files to upload and what outcome to expect; the server never reads them when it scores
    an upload (verdicts come from the four layers alone)."""
    import generate_samples

    out = []
    for doc, selfie, expected, group, label, how in generate_samples.CASES:
        out.append({"id": doc.split(".")[0], "label": label, "expected": expected, "group": group,
                    "how": how, "document": doc, "selfie": selfie,
                    "doc_mode": getattr(generate_samples, "CASE_MODES", {}).get(doc, "passport")})
    return tuple(out)


SAMPLE_CASES = _load_sample_cases()
_DOC_TYPES = {"TD3": "PASSPORT", "MRV-A": "VISA", "TD1": "NATIONAL_ID", "DL": "DRIVING_LICENCE"}
REQUIRED_SAMPLES = tuple(sorted({c["document"] for c in SAMPLE_CASES} | {c["selfie"] for c in SAMPLE_CASES}))

try:  # return freed image buffers to the OS after each scan (glibc); keeps RSS low on 512 MB hosts
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:  # non-glibc platforms (macOS, Windows, musl)
    _LIBC = None


def _release_memory() -> None:
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass


os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

_samples_state: Dict[str, Any] = {"status": "unknown", "error": None, "attempted_at": 0.0}
_samples_lock = threading.Lock()


def _samples_present() -> bool:
    return all(os.path.isfile(os.path.join(SAMPLES_DIR, f)) for f in REQUIRED_SAMPLES)


def ensure_sample_docs() -> None:
    """
    Create sample_docs/ with generate_samples.py when it is missing or incomplete.
    The Docker build normally does this already (generation is offline and uses the
    synthetic portraits in ./portraits). Runs in a background thread so the server
    binds its port immediately.
    """
    with _samples_lock:
        if _samples_present():
            _samples_state.update(status="ready", error=None)
            return
        if _samples_state["status"] == "generating":
            return
        _samples_state.update(status="generating", error=None, attempted_at=time.time())
    try:
        import generate_samples

        generate_samples.generate(SAMPLES_DIR)
        ok = _samples_present()
        _samples_state.update(status="ready" if ok else "unavailable",
                              error=None if ok else "generator finished without every sample file")
        print(f"[VeriBorder] Generated specimen samples in {SAMPLES_DIR}")
    except Exception as exc:  # noqa: BLE001 - the API must still work without demo files
        _samples_state.update(status="unavailable", error=str(exc))
        print(f"[VeriBorder] WARNING: could not generate samples ({exc}); test samples disabled")


if _samples_present():
    _samples_state["status"] = "ready"
else:
    threading.Thread(target=ensure_sample_docs, name="sample-generator", daemon=True).start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db()
    yield


app = FastAPI(
    title="VeriBorder AI",
    description="P29 - AI-Based Fake Identity & Document Screening System (synthetic demo)",
    version="1.0.0",
    lifespan=lifespan,
)
# Starlette moves any upload over 1 MB to a temporary file on disk while it parses the form.
# Raise that to the upload limit so Privacy Shield scans really stay in memory. Larger files are
# still parsed through disk, then refused with 413, so they cannot fill the RAM.
MultiPartParser.max_file_size = MAX_UPLOAD_BYTES + 1

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("VERIBORDER_CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
# Specimen test documents for the "Load Test Sample" menu, served at /samples
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_upload(upload: UploadFile, label: str) -> tuple:
    """Read and validate an uploaded image in memory. Returns (raw bytes, Pillow format).
    The ORIGINAL bytes are kept untouched because ELA and EXIF need them."""
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail=f"{label}: empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{label}: file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(status_code=415, detail=f"{label}: not a readable image ({exc})") from exc
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(status_code=415, detail=f"{label}: unsupported image format {fmt or 'unknown'}")
    return data, fmt


def _store_upload(data: bytes, fmt: str, label: str, scan_id: str) -> str:
    """Standard mode only: keep a copy of the upload for the scan history (never in Privacy Shield mode)."""
    path = os.path.join(UPLOAD_DIR, f"{scan_id}_{label}{FORMAT_EXT.get(fmt, '.img')}")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def mask_id_number(value: Optional[str]) -> Optional[str]:
    """Privacy Shield masking: keep the last 4 characters, X out the rest, grouped in fours
    from the right (K4821739 -> XXXX-1739, 123456789012 -> XXXX-XXXX-9012)."""
    if not value:
        return value
    raw = re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()
    if len(raw) <= 4:
        return "X" * len(raw)
    masked = "X" * (len(raw) - 4) + raw[-4:]
    groups = []
    while masked:
        groups.insert(0, masked[-4:])
        masked = masked[:-4]
    return "-".join(groups)


def _mask_payload(payload: Dict[str, Any], numbers: list) -> Dict[str, Any]:
    """Replace every occurrence of the raw ID numbers anywhere in the response (MRZ lines,
    check-digit fields, flag texts, watchlist records) with their masked form."""
    import json

    text = json.dumps(payload, ensure_ascii=False)
    for num in sorted({n for n in numbers if n and len(n) >= 4}, key=len, reverse=True):
        text = text.replace(num, mask_id_number(num))
    return json.loads(text)


def _jpeg_data_uri(bgr, long_side: int = 640, quality: int = 80) -> Optional[str]:
    import base64

    import cv2

    if bgr is None or getattr(bgr, "size", 0) == 0:
        return None
    img = verifier.downscale_long_side(bgr, long_side)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii") if ok else None


def _face_crop(bgr, box) -> Optional[str]:
    """Padded crop around a detected face box, for the side-by-side biometric panel."""
    try:
        x, y, w, h = [int(v) for v in box]
    except (TypeError, ValueError):
        return None
    H, W = bgr.shape[:2]
    pad_x, pad_y = int(w * 0.30), int(h * 0.40)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(W, x + w + pad_x), min(H, y + h + int(h * 0.25))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return _jpeg_data_uri(bgr[y0:y1, x0:x1], 260, 85)


def _prune_uploads() -> None:
    """Keep disk usage bounded on small hosts (oldest files removed first)."""
    try:
        files = [os.path.join(UPLOAD_DIR, f) for f in os.listdir(UPLOAD_DIR)]
        files = [f for f in files if os.path.isfile(f)]
        if len(files) <= MAX_STORED_UPLOADS:
            return
        files.sort(key=os.path.getmtime)
        for f in files[: len(files) - MAX_STORED_UPLOADS]:
            try:
                os.remove(f)
            except OSError:
                pass
    except OSError:
        pass


def _public_url(path: str) -> str:
    return "/uploads/" + os.path.basename(path)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
def _page(path: str):
    def handler() -> HTMLResponse:
        # Always revalidate, so a new deploy's ?v= asset links are picked up. The service worker uses the
        # X-VeriBorder-Page header to tell our pages from the host's "starting up" page.
        return HTMLResponse(pages.site().html(path), headers={"Cache-Control": "no-cache", "X-VeriBorder-Page": "1"})
    return handler


for _path in pages.site().pages:
    app.add_api_route(_path, _page(_path), methods=["GET", "HEAD"], include_in_schema=False)


@app.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
def robots() -> Response:
    return Response(pages.site().robots(), media_type="text/plain")


@app.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
def sitemap() -> Response:
    return Response(pages.site().sitemap(), media_type="application/xml")


@app.api_route("/sw.js", methods=["GET", "HEAD"], include_in_schema=False)
def service_worker() -> Response:
    return Response(pages.site().service_worker, media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.api_route("/manifest.webmanifest", methods=["GET", "HEAD"], include_in_schema=False)
def manifest() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "manifest.webmanifest"), media_type="application/manifest+json")


@app.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "icons", "favicon.ico"), media_type="image/x-icon")


@app.get("/api/health")
def health(full: bool = Query(False, description="include engine diagnostics")) -> Dict[str, Any]:
    """Wake-up ping. The home page calls it on load so a sleeping Render instance starts
    while the visitor is still reading; it does no work beyond answering."""
    if not full:
        return {"status": "ok"}
    tesseract_version: Optional[str]
    try:
        tesseract_version = str(verifier.pytesseract.get_tesseract_version())
    except Exception:  # noqa: BLE001
        tesseract_version = None
    return {
        "status": "ok",
        "time": _now_iso(),
        "tesseract": tesseract_version,
        "face_cascades_loaded": len(verifier._FACE_CASCADES),
        "eye_cascade_loaded": verifier._EYE_CASCADE is not None,
        "face_model": "sface" if verifier._SFACE is not None else "lbp",
        "samples": _samples_state["status"],
    }


@app.get("/api/samples")
def samples() -> Dict[str, Any]:
    """Test cases for the UI's "Load Test Sample" menu (and whether their files exist yet)."""
    if _samples_state["status"] != "ready" and _samples_present():
        _samples_state.update(status="ready", error=None)
    elif _samples_state["status"] == "unavailable" and time.time() - _samples_state["attempted_at"] > 300:
        threading.Thread(target=ensure_sample_docs, name="sample-generator", daemon=True).start()
    ready = _samples_state["status"] == "ready"
    cases = [dict(c, document_url="/samples/" + c["document"], selfie_url="/samples/" + c["selfie"])
             for c in SAMPLE_CASES]
    return {"status": _samples_state["status"], "ready": ready, "error": _samples_state["error"],
            "cases": cases}


class _ReportCache:
    """Small in-memory LRU of recent result payloads for /api/report (no images, ~10 KB each)."""

    def __init__(self, size: int = 60) -> None:
        self.size = size
        self._data: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def put(self, key: str, value: Dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._data.get(key)


_REPORTS = _ReportCache()

LOW_QUALITY_VERDICT = "CHECK AGAIN — LOW IMAGE QUALITY"


LIVENESS_MIN_MOTION_PERCENT = 1.5


def _parse_liveness(raw: Optional[str]) -> Dict[str, Any]:
    """The webcam liveness result measured in the browser (frame motion over 1.2 s).
    Uploaded photos carry none. Only a well-formed PASS / FAIL is accepted."""
    import json

    if not raw:
        return {"status": "NOT_PERFORMED", "source": "upload"}
    try:
        data = json.loads(raw)
        status = str(data.get("status", "")).upper()
        motion = float(data.get("motion", 0.0))
    except (ValueError, TypeError, AttributeError):
        return {"status": "INVALID", "source": "webcam"}
    if status not in ("PASS", "FAIL"):
        return {"status": "INVALID", "source": "webcam"}
    threshold = LIVENESS_MIN_MOTION_PERCENT   # the server's threshold, not the client's
    if status == "PASS" and motion < threshold:
        status = "FAIL"
    return {"status": status, "source": "webcam", "motion_percent": round(max(0.0, min(motion, 100.0)), 2),
            "threshold_percent": round(threshold, 2)}


def _safe_quality(path: str, kind: str) -> Dict[str, Any]:
    try:
        return verifier.check_image_quality(path, kind)
    except Exception as exc:  # noqa: BLE001 - the gate must never block a scan on its own error
        return {"kind": kind, "ok": True, "problems": [], "error": f"quality check failed: {exc}"}


def _truthy(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "on", "yes")


def _anonymous_flags(flags: list) -> list:
    """Privacy Shield audit row: which checks fired, without any personal detail text."""
    return [{"code": f.get("code"), "severity": f.get("severity"), "title": f.get("title"),
             "detail": "", "penalty": f.get("penalty", 0), "layer": f.get("layer")} for f in flags]


def _save_record(privacy: bool, scan_id: str, timestamp: str, verdict: str, trust_score, flags: list,
                 mrz: Dict[str, Any], face_signature) -> None:
    if privacy:
        # Anonymised audit counter only: no images, names, ID numbers, dates or face vectors.
        database.save_scan_record(scan_id=scan_id, doc_number=None, holder_name=None, nationality=None,
                                  dob=None, expiry_date=None, trust_score=trust_score, verdict=verdict,
                                  flags=_anonymous_flags(flags), face_signature=None, timestamp=timestamp)
        return
    database.save_scan_record(scan_id=scan_id, doc_number=mrz.get("doc_number"), holder_name=mrz.get("full_name"),
                              nationality=mrz.get("nationality"), dob=mrz.get("dob"),
                              expiry_date=mrz.get("expiry_date"), trust_score=trust_score, verdict=verdict,
                              flags=flags, face_signature=face_signature or None, timestamp=timestamp)


def _low_quality_payload(scan_id: str, quality: Dict[str, Any], media: Dict[str, Any], proof: Dict[str, Any],
                         timings: Dict[str, float], t0: float, privacy: bool, mode: str) -> Dict[str, Any]:
    parts = []
    for key, name in (("document", "document photo"), ("selfie", "face photo")):
        q = quality[key]
        if not q.get("ok", True):
            parts.append(f"The uploaded {name} is {' and '.join(q.get('problems') or ['unclear'])}")
    detail = "; ".join(parts) + ". Please retake or upload a clearer, well-lit photo."
    flags = [{"code": "LOW_IMAGE_QUALITY", "severity": "HIGH", "title": "LOW IMAGE QUALITY",
              "detail": detail, "penalty": 0, "layer": "QUALITY"}]
    timestamp = _now_iso()
    _save_record(privacy, scan_id, timestamp, "FLAG — LOW IMAGE QUALITY", None, flags, {}, None)
    return {
        "scan_id": scan_id,
        "timestamp": timestamp,
        "verdict": LOW_QUALITY_VERDICT,
        "verdict_code": "FLAG",
        "quality_gate": True,
        "doc_mode": mode,
        "privacy_mode": privacy,
        "trust_score": None,
        "critical_count": 0,
        "flags": flags,
        "document": {},
        "layers": {"quality": quality},
        "media": media,
        "proof": proof,
        "engine": None,
        "timings": timings,
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 1),
        "disclaimer": "Image quality too low for the forensic layers; no authenticity decision was made.",
    }


def _run(fn, fallback, *args, **kwargs):
    """Run one layer; a failing layer must never kill the whole scan."""
    t = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        result = fallback(exc)
    return result, round((time.perf_counter() - t) * 1000, 1)


_POOL = None


def _pool():
    """Two workers: Tesseract runs as a subprocess, so OCR overlaps with ELA + face matching."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="layer")
    return _POOL


@app.post("/api/screen")
def screen(
    document_image: UploadFile = File(..., description="Passport / ID data page image"),
    live_selfie: UploadFile = File(..., description="Live webcam capture of the traveller"),
    liveness: Optional[str] = Form(None, description="Browser liveness result (JSON) for webcam captures"),
    doc_mode: Optional[str] = Form("passport", description="passport (MRZ check) or general (DL / college ID / PAN)"),
    privacy_mode: Optional[str] = Form("false", description="true: RAM-only scan, no PII stored, ID numbers masked"),
) -> JSONResponse:
    """Run every screening layer and log the decision to SQLite (anonymised in Privacy Shield mode)."""
    t0 = time.perf_counter()
    privacy = _truthy(privacy_mode)
    mode = "general" if str(doc_mode or "").strip().lower().startswith("gen") else "passport"
    live = _parse_liveness(liveness)
    scan_id = "SCN-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:8].upper()
    timings: Dict[str, float] = {}

    doc_bytes, doc_fmt = _read_upload(document_image, "document")
    selfie_bytes, selfie_fmt = _read_upload(live_selfie, "selfie")

    # Decode once and downscale immediately (longest side 1000 px) - every layer except
    # ELA / EXIF reads these arrays. Privacy Shield scans never touch the disk.
    t = time.perf_counter()
    doc_src = verifier.decode_image(doc_bytes, verifier.ALIGN_SOURCE_SIDE)   # alignment source
    doc_bgr = verifier.downscale_long_side(doc_src, verifier.MAX_WORK_SIDE)
    selfie_bgr = verifier.decode_image(selfie_bytes)
    timings["decode_ms"] = round((time.perf_counter() - t) * 1000, 1)

    media: Dict[str, Any] = {"document_url": None, "aligned_url": None, "selfie_url": None, "ela_heatmap_url": None}
    ela_path = None
    aligned_out = None
    if not privacy:
        doc_path = _store_upload(doc_bytes, doc_fmt, "document", scan_id)
        selfie_path = _store_upload(selfie_bytes, selfie_fmt, "selfie", scan_id)
        media.update(document_url=_public_url(doc_path), selfie_url=_public_url(selfie_path))
        ela_path = os.path.join(UPLOAD_DIR, f"{scan_id}_ela.jpg")
        aligned_out = os.path.join(UPLOAD_DIR, f"{scan_id}_aligned.jpg")

    # Pre-processing - auto-crop + perspective straightening of a photographed document.
    alignment, timings["align_ms"] = _run(
        verifier.auto_align_document,
        lambda exc: {"applied": False, "reason": f"alignment failed: {exc}", "image": doc_bgr},
        doc_src, aligned_out)
    read_bgr = alignment.get("image")
    if read_bgr is None:
        read_bgr = doc_bgr
    if alignment.get("applied") and aligned_out:
        media["aligned_url"] = _public_url(aligned_out)
    proof: Dict[str, Any] = {"document": _jpeg_data_uri(read_bgr), "ela": None,
                             "document_face": None, "selfie_face": None}

    # Layer 0 - image quality gate. A blurry or badly lit photo gets "CHECK AGAIN".
    t = time.perf_counter()
    quality = {"document": _safe_quality(read_bgr, "document"), "selfie": _safe_quality(selfie_bgr, "face")}
    timings["quality_ms"] = round((time.perf_counter() - t) * 1000, 1)
    if not (quality["document"]["ok"] and quality["selfie"]["ok"]):
        proof["selfie_face"] = _jpeg_data_uri(selfie_bgr, 260, 85)
        payload = _low_quality_payload(scan_id, quality, media, proof, timings, t0, privacy, mode)
        _REPORTS.put(scan_id, {k: v for k, v in payload.items() if k != "proof"})
        if not privacy:
            _prune_uploads()
        return JSONResponse(payload)

    # Layer 2 (OCR) runs in a worker while ELA, EXIF and the face match run here.
    def _ocr():
        if mode == "general":
            return _run(verifier.extract_general_id_fields,
                        lambda exc: {"mrz_found": False, "ocr_ok": False, "ocr_error": f"OCR layer failed: {exc}",
                                     "checksum_errors": [], "mode": "general"}, read_bgr)
        return _run(verifier.extract_and_verify_mrz,
                    lambda exc: {"mrz_found": False, "ocr_ok": False, "ocr_error": f"MRZ layer failed: {exc}",
                                 "checksum_errors": []}, read_bgr, alignment.get("image_full"))

    ocr_future = _pool().submit(_ocr)

    # Layer 1 - Error Level Analysis + EXIF metadata (original bytes, native JPEG grid)
    ela, timings["ela_ms"] = _run(
        verifier.perform_ela_forensics,
        lambda exc: {"tampered": False, "anomaly_percent": 0.0, "integrity_score": 0.0, "suspicious_regions": [],
                     "error": f"ELA failed: {exc}", "note": "ELA unavailable"},
        doc_bytes, ela_path, "camera" if mode == "general" else "document")
    metadata, timings["metadata_ms"] = _run(
        verifier.analyze_image_metadata,
        lambda exc: {"status": "UNREADABLE", "error": f"metadata read failed: {exc}", "editing_software": []},
        doc_bytes)
    if ela_path and os.path.exists(ela_path):
        media["ela_heatmap_url"] = _public_url(ela_path)
    heat = ela.pop("heatmap_jpeg", None)
    if heat:
        import base64

        proof["ela"] = "data:image/jpeg;base64," + base64.b64encode(heat).decode("ascii")

    # Layer 3 - Biometrics
    bio, timings["biometric_ms"] = _run(
        verifier.verify_biometric_face,
        lambda exc: {"face_matched": False, "status": "ERROR", "similarity": 0.0, "confidence": 0.0,
                     "face_signature": [], "error": f"Biometric layer failed: {exc}",
                     "document_face": {"detected": False}, "selfie_face": {"detected": False}},
        read_bgr, selfie_bgr)
    proof["document_face"] = _face_crop(read_bgr, (bio.get("document_face") or {}).get("box"))
    proof["selfie_face"] = _face_crop(selfie_bgr, (bio.get("selfie_face") or {}).get("box"))

    # Photo substitution: main photo against ghost portrait and page grain
    portrait, timings["portrait_ms"] = _run(verifier.check_portrait, lambda exc: {"error": f"portrait check failed: {exc}"},
                                            alignment, bio, doc_src)
    del doc_src

    mrz, timings["ocr_ms"] = ocr_future.result()
    alignment.pop("image_full", None)
    timings["mrz_ms"] = timings["ocr_ms"]          # older clients read this key

    # Database intelligence (watchlist + same face under another identity)
    t = time.perf_counter()
    doc_number = mrz.get("doc_number")
    dup_threshold = DUPLICATE_FACE_THRESHOLD_SFACE if bio.get("engine") == "sface" else DUPLICATE_FACE_THRESHOLD
    blacklist_hit = database.check_blacklist(doc_number) if doc_number else None
    duplicates = database.check_multiple_identities(
        doc_number, bio.get("face_signature") or None, threshold=dup_threshold,
        holder_name=mrz.get("full_name"), dob=mrz.get("dob"),
    ) if doc_number else []
    timings["database_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 4 - Verdict
    risk = verifier.compute_risk_verdict(ela, mrz, bio, blacklist_hit, duplicates, metadata, live, doc_mode=mode,
                                         portrait=portrait)
    if bio.get("status") == "ERROR":
        risk["flags"].append({"code": "BIOMETRIC_ERROR", "severity": "HIGH", "title": "Biometric layer error",
                              "detail": bio.get("error"), "penalty": 0, "layer": "BIOMETRIC"})

    timestamp = _now_iso()
    _save_record(privacy, scan_id, timestamp, risk["verdict"], risk["trust_score"], risk["flags"], mrz,
                 bio.get("face_signature"))
    if privacy and doc_number and bio.get("face_signature"):
        # RAM-only identity index (never written to disk, lost on restart) so duplicate-identity
        # detection still works between Privacy Shield scans.
        database.remember_volatile_identity(doc_number, bio.get("face_signature"), mrz.get("full_name"),
                                            mrz.get("dob"), risk["verdict"], timestamp)
    if not privacy:
        _prune_uploads()

    ela_public = {k: v for k, v in ela.items() if k != "heatmap_path"}
    ela_public["heatmap_url"] = media["ela_heatmap_url"]
    mrz_public = {k: v for k, v in mrz.items() if k != "raw_text"}
    mrz_public["raw_ocr_excerpt"] = "" if privacy else (mrz.get("raw_text") or "")[:400]
    bio_public = {k: v for k, v in bio.items() if k not in ("document_face_signature", "face_signature")}

    # Live engine transparency: the raw figures every verdict was computed from
    details = mrz.get("checksum_details") or {}
    if "composite" in details:
        mrz_line = f"MRZ Composite Check: {'PASS' if details['composite'].get('valid') else 'FAIL'}"
    elif mrz.get("document_type") == "DL" and details:
        mrz_line = f"Licence Number Check: {'PASS' if mrz.get('checksum_valid') else 'FAIL'}"
    elif mrz.get("mrz_unreadable"):
        mrz_line = "MRZ: found but not readable, new photo needed"
    elif details:
        mrz_line = f"MRZ Check Digits ({mrz.get('mrz_type')}): {'PASS' if mrz.get('checksum_valid') else 'FAIL'}"
    elif mode == "general":
        mrz_line = "General Photo ID: printed fields read (" + (", ".join(mrz.get("fields_found") or []) or "none") + ")"
    else:
        mrz_line = "MRZ: NOT FOUND (scored as General Photo ID)"
    engine = {
        "mrz": {
            "type": mrz.get("mrz_type"),
            "checksum_valid": mrz.get("checksum_valid"),
            "checks": {k: bool(v.get("valid")) for k, v in details.items()},
            "summary": mrz_line,
        },
        "ela": {
            "profile": ela.get("profile"),
            "peak_median_ratio": ela.get("peak_median_ratio"),
            "median_block_error_32px": ela.get("median_block_error_32px"),
            "largest_cluster_blocks": ela.get("largest_flagged_cluster_blocks"),
            "summary": f"ELA Peak/Median Ratio: {float(ela.get('peak_median_ratio') or 0):.2f}x",
        },
        "metadata": {
            "status": metadata.get("status"),
            "summary": f"EXIF Metadata: {metadata.get('status')}"
                       + (f" ({', '.join(metadata.get('editing_software') or [])})" if metadata.get("editing_software") else ""),
        },
        "biometric": {
            "engine": bio.get("engine"),
            "cosine_similarity": bio.get("similarity"),
            "threshold": bio.get("threshold"),
            "summary": f"Biometric Cosine Sim: {float(bio.get('similarity') or 0):.2f}",
        },
        "watchlist": {
            "hits": 1 if blacklist_hit else 0,
            "duplicate_identity_hits": len(duplicates),
            "summary": f"Watchlist Query: {1 if blacklist_hit else 0} hit{'' if blacklist_hit else 's'}"
                       f" · Identity Query: {len(duplicates)} hit{'' if len(duplicates) == 1 else 's'}",
        },
    }

    payload = {
        "scan_id": scan_id,
        "timestamp": timestamp,
        "doc_mode": mode,
        "privacy_mode": privacy,
        "verdict": risk["verdict"],
        "verdict_code": risk["verdict_code"],
        "trust_score": risk["trust_score"],
        "critical_count": risk["critical_count"],
        "flags": risk["flags"],
        "document": {
            "doc_number": doc_number,
            "surname": mrz.get("surname"),
            "given_names": mrz.get("given_names"),
            "full_name": mrz.get("full_name"),
            "nationality": mrz.get("nationality"),
            "sex": mrz.get("sex"),
            "gender": mrz.get("gender"),
            "document_type": _DOC_TYPES.get(mrz.get("mrz_type") or mrz.get("document_type"))
                             or mrz.get("document_type"),
            "visa": mrz.get("visa"),
            "licence": mrz.get("licence"),
            "dob": mrz.get("dob"),
            "expiry_date": mrz.get("expiry_date"),
            "is_expired": mrz.get("is_expired"),
        },
        "layers": {
            "ela": ela_public,
            "metadata": metadata,
            "alignment": {k: v for k, v in alignment.items() if k not in ("path", "image", "image_full")},
            "liveness": live,
            "portrait": portrait,
            "mrz": mrz_public,
            "biometric": bio_public,
            "watchlist": {"hit": blacklist_hit is not None, "record": blacklist_hit},
            "multiple_identity": {"hit": bool(duplicates), "matches": duplicates,
                                  "threshold": dup_threshold},
            "quality": quality,
        },
        "media": media,
        "engine": engine,
        "timings": timings,
        "disclaimer": "Demo screening aid. MRZ check digits prove internal consistency only; "
                      "decisions require officer review.",
    }
    if privacy:
        payload = _mask_payload(payload, [doc_number] + [d.get("doc_number") for d in duplicates]
                                + [(blacklist_hit or {}).get("doc_number")])
        payload["privacy"] = {"stored_images": False, "stored_personal_data": False, "id_number_masked": True,
                              "note": "Processed in memory only. The audit log keeps the verdict and check "
                                      "codes without names, ID numbers, dates, images or face data."}
    payload["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _REPORTS.put(scan_id, payload)
    payload = dict(payload, proof=proof)
    _release_memory()
    return JSONResponse(payload)


@app.get("/api/report/{scan_id}")
def report(scan_id: str) -> Response:
    """On-demand PDF record of one verification (kept in memory for the last scans only)."""
    if not re.fullmatch(r"SCN-\d{14}-[0-9A-F]{8}", scan_id or ""):
        raise HTTPException(status_code=400, detail="Invalid scan id.")
    payload = _REPORTS.get(scan_id)
    if payload is None:
        raise HTTPException(status_code=404,
                            detail="This report is no longer available on the server. Verify the document again.")
    import report_pdf  # loaded on first use only, keeps start-up memory low

    pdf = report_pdf.build_report(payload)
    _release_memory()
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="VeriBorder_Report_{scan_id}.pdf"',
                             "Cache-Control": "no-store"})


def _public_scan(scan: Dict[str, Any]) -> Dict[str, Any]:
    """History is open to every visitor, so it must not identify anyone. The random end of the scan id is
    removed too: with the full id, a stranger could open that scan's PDF report or stored photos."""
    initials = " ".join(f"{word[0]}." for word in (scan.get("holder_name") or "").split())
    return {"scan_id": scan["scan_id"][:-8] + "XXXXXXXX", "timestamp": scan["timestamp"],
            "verdict": scan["verdict"], "trust_score": scan["trust_score"],
            "doc_number": mask_id_number(scan.get("doc_number")), "holder_name": initials or None,
            "flags": _anonymous_flags(scan["flags"])}


@app.get("/api/logs")
def logs(limit: int = Query(15, ge=1, le=200)) -> Dict[str, Any]:
    return {"metrics": database.get_scan_metrics(),
            "scans": [_public_scan(s) for s in database.get_recent_scans(limit)]}


@app.delete("/api/logs")
def clear_logs() -> Dict[str, Any]:
    removed = database.clear_scan_history()
    for f in os.listdir(UPLOAD_DIR):
        p = os.path.join(UPLOAD_DIR, f)
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass
    return {"status": "cleared", "removed": removed, "metrics": database.get_scan_metrics()}


@app.get("/api/blacklist")
@app.get("/api/watchlist")
def blacklist() -> Dict[str, Any]:
    entries = database.get_blacklist()
    return {"count": len(entries), "entries": entries}


class WatchlistEntry(BaseModel):
    doc_number: str = Field(..., description="Document number to flag (letters and digits)")
    reason: str = Field(..., description="Why the document is flagged")
    alert_level: str = Field("RED", description="RED, ORANGE or YELLOW")
    holder_name: Optional[str] = None
    nationality: Optional[str] = None


_DOC_RE = re.compile(r"[A-Z0-9]{5,15}")


def _clean_doc_number(raw: str) -> str:
    doc = (raw or "").upper().replace(" ", "").replace("<", "")
    if not _DOC_RE.fullmatch(doc):
        raise HTTPException(status_code=422, detail="Document number must be 5 to 15 letters or digits.")
    return doc


@app.post("/api/watchlist", status_code=201)
def watchlist_add(entry: WatchlistEntry) -> Dict[str, Any]:
    """Officer action: flag a document number. Every later scan of it is rejected."""
    doc = _clean_doc_number(entry.doc_number)
    reason = " ".join((entry.reason or "").split())
    if not 3 <= len(reason) <= 200:
        raise HTTPException(status_code=422, detail="Reason must be 3 to 200 characters.")
    level = (entry.alert_level or "RED").upper()
    if level not in ("RED", "ORANGE", "YELLOW"):
        raise HTTPException(status_code=422, detail="Alert level must be RED, ORANGE or YELLOW.")
    name = " ".join((entry.holder_name or "").split())[:80] or None
    nat = (entry.nationality or "").strip().upper()[:3] or None
    record = database.add_blacklist_entry(doc, reason, level, name, nat)
    return {"status": "added", "entry": record, "count": len(database.get_blacklist())}


@app.delete("/api/watchlist/{doc_number}")
def watchlist_remove(doc_number: str) -> Dict[str, Any]:
    """Officer action: remove a document number from the watchlist."""
    doc = _clean_doc_number(doc_number)
    if not database.remove_blacklist_entry(doc):
        raise HTTPException(status_code=404, detail=f"{doc} is not on the watchlist.")
    return {"status": "removed", "doc_number": doc, "count": len(database.get_blacklist())}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), workers=1)
