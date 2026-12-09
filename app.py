"""
VeriBorder AI - FastAPI service
===============================

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000

Render (free tier) start command:
    docker (see Dockerfile / render.yaml), listening on port 10000

Endpoints
---------
GET    /               identity verification web app (static/index.html)
POST   /api/screen     run the 4-layer pipeline on document_image + live_selfie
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
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import database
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
                    "how": how, "document": doc, "selfie": selfie})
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

PLACEHOLDER_INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VeriBorder AI</title></head>
<body style="font-family:system-ui;background:#F8FAFC;color:#0F172A;padding:24px">
<h1>VeriBorder</h1><p>Backend is running. API docs: <a style="color:#0F172A" href="/docs">/docs</a></p>
</body></html>"""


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


def _save_upload(upload: UploadFile, label: str, scan_id: str) -> str:
    """Validate an uploaded image and store its ORIGINAL bytes (ELA needs them untouched)."""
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
    path = os.path.join(UPLOAD_DIR, f"{scan_id}_{label}{FORMAT_EXT.get(fmt, '.img')}")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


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
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        # always revalidate the page so a new deploy's ?v= asset links are picked up
        return FileResponse(index_path, media_type="text/html", headers={"Cache-Control": "no-cache"})
    return HTMLResponse(PLACEHOLDER_INDEX)


@app.get("/api/health")
def health() -> Dict[str, Any]:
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


def _low_quality_payload(scan_id: str, quality: Dict[str, Any], doc_path: str, selfie_path: str,
                         timings: Dict[str, float], t0: float) -> Dict[str, Any]:
    parts = []
    for key, name in (("document", "document photo"), ("selfie", "face photo")):
        q = quality[key]
        if not q.get("ok", True):
            parts.append(f"The uploaded {name} is {' and '.join(q.get('problems') or ['unclear'])}")
    detail = "; ".join(parts) + ". Please retake or upload a clearer, well-lit photo."
    flags = [{"code": "LOW_IMAGE_QUALITY", "severity": "HIGH", "title": "LOW IMAGE QUALITY",
              "detail": detail, "penalty": 0, "layer": "QUALITY"}]
    timestamp = _now_iso()
    database.save_scan_record(
        scan_id=scan_id, doc_number=None, holder_name=None, nationality=None, dob=None, expiry_date=None,
        trust_score=None, verdict="FLAG — LOW IMAGE QUALITY", flags=flags, face_signature=None, timestamp=timestamp,
    )
    return {
        "scan_id": scan_id,
        "timestamp": timestamp,
        "verdict": LOW_QUALITY_VERDICT,
        "verdict_code": "FLAG",
        "quality_gate": True,
        "trust_score": None,
        "critical_count": 0,
        "flags": flags,
        "document": {},
        "layers": {"quality": quality},
        "media": {"document_url": _public_url(doc_path), "selfie_url": _public_url(selfie_path),
                  "ela_heatmap_url": None},
        "engine": None,
        "timings": timings,
        "processing_time_ms": round((time.perf_counter() - t0) * 1000, 1),
        "disclaimer": "Image quality too low for the forensic layers; no authenticity decision was made.",
    }


@app.post("/api/screen")
def screen(
    document_image: UploadFile = File(..., description="Passport / ID data page image"),
    live_selfie: UploadFile = File(..., description="Live webcam capture of the traveller"),
    liveness: Optional[str] = Form(None, description="Browser liveness result (JSON) for webcam captures"),
) -> JSONResponse:
    """Run all four screening layers and log the decision to SQLite."""
    t0 = time.perf_counter()
    live = _parse_liveness(liveness)
    scan_id = "SCN-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:8].upper()

    doc_path = _save_upload(document_image, "document", scan_id)
    selfie_path = _save_upload(live_selfie, "selfie", scan_id)
    ela_path = os.path.join(UPLOAD_DIR, f"{scan_id}_ela.jpg")
    timings: Dict[str, float] = {}

    # Pre-processing - auto-crop + perspective straightening of a photographed document.
    # OCR / MRZ / face matching read the straightened copy; ELA and EXIF keep the original.
    t = time.perf_counter()
    try:
        alignment = verifier.auto_align_document(doc_path, os.path.join(UPLOAD_DIR, f"{scan_id}_aligned.jpg"))
    except Exception as exc:  # noqa: BLE001 - alignment is best-effort
        alignment = {"applied": False, "reason": f"alignment failed: {exc}", "path": doc_path}
    read_path = alignment.get("path") or doc_path
    timings["align_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 0 - image quality gate. A blurry or badly lit photo cannot be judged
    # reliably, so it gets "CHECK AGAIN" instead of a possibly false "FAKE".
    t = time.perf_counter()
    quality = {"document": _safe_quality(read_path, "document"), "selfie": _safe_quality(selfie_path, "face")}
    timings["quality_ms"] = round((time.perf_counter() - t) * 1000, 1)
    if not (quality["document"]["ok"] and quality["selfie"]["ok"]):
        payload = _low_quality_payload(scan_id, quality, doc_path, selfie_path, timings, t0)
        _REPORTS.put(scan_id, payload)
        _prune_uploads()
        return JSONResponse(payload)

    # Layer 1 - Error Level Analysis
    t = time.perf_counter()
    try:
        ela = verifier.perform_ela_forensics(doc_path, ela_path)
    except Exception as exc:  # noqa: BLE001 - one layer failing must not kill the scan
        ela = {"tampered": False, "anomaly_percent": 0.0, "integrity_score": 0.0,
               "suspicious_regions": [], "error": f"ELA failed: {exc}", "note": "ELA unavailable"}
    try:
        metadata = verifier.analyze_image_metadata(doc_path)
    except Exception as exc:  # noqa: BLE001
        metadata = {"status": "UNREADABLE", "error": f"metadata read failed: {exc}", "editing_software": []}
    timings["ela_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 2 - MRZ OCR + checksums
    t = time.perf_counter()
    try:
        mrz = verifier.extract_and_verify_mrz(read_path)
    except Exception as exc:  # noqa: BLE001
        mrz = {"mrz_found": False, "ocr_ok": False, "ocr_error": f"MRZ layer failed: {exc}",
               "checksum_errors": []}
    timings["mrz_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 3 - Biometrics
    t = time.perf_counter()
    try:
        bio = verifier.verify_biometric_face(read_path, selfie_path)
    except Exception as exc:  # noqa: BLE001
        bio = {"face_matched": False, "status": "ERROR", "similarity": 0.0, "confidence": 0.0,
               "face_signature": [], "error": f"Biometric layer failed: {exc}",
               "document_face": {"detected": False}, "selfie_face": {"detected": False}}
    timings["biometric_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Database intelligence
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
    risk = verifier.compute_risk_verdict(ela, mrz, bio, blacklist_hit, duplicates, metadata, live)
    if bio.get("status") == "ERROR":
        risk["flags"].append({"code": "BIOMETRIC_ERROR", "severity": "HIGH", "title": "Biometric layer error",
                              "detail": bio.get("error"), "penalty": 0, "layer": "BIOMETRIC"})

    timestamp = _now_iso()
    database.save_scan_record(
        scan_id=scan_id,
        doc_number=doc_number,
        holder_name=mrz.get("full_name"),
        nationality=mrz.get("nationality"),
        dob=mrz.get("dob"),
        expiry_date=mrz.get("expiry_date"),
        trust_score=risk["trust_score"],
        verdict=risk["verdict"],
        flags=risk["flags"],
        face_signature=bio.get("face_signature") or None,
        timestamp=timestamp,
    )
    _prune_uploads()
    _release_memory()

    processing_ms = round((time.perf_counter() - t0) * 1000, 1)
    ela_public = {k: v for k, v in ela.items() if k != "heatmap_path"}
    ela_public["heatmap_url"] = _public_url(ela_path) if os.path.exists(ela_path) else None
    mrz_public = {k: v for k, v in mrz.items() if k != "raw_text"}
    mrz_public["raw_ocr_excerpt"] = (mrz.get("raw_text") or "")[:400]
    bio_public = {k: v for k, v in bio.items() if k not in ("document_face_signature",)}

    # Live engine transparency: the raw figures every verdict was computed from
    details = mrz.get("checksum_details") or {}
    if "composite" in details:
        mrz_line = f"MRZ Composite Check: {'PASS' if details['composite'].get('valid') else 'FAIL'}"
    elif mrz.get("document_type") == "DL" and details:
        mrz_line = f"Licence Number Check: {'PASS' if mrz.get('checksum_valid') else 'FAIL'}"
    elif details:
        mrz_line = f"MRZ Check Digits ({mrz.get('mrz_type')}): {'PASS' if mrz.get('checksum_valid') else 'FAIL'}"
    else:
        mrz_line = "MRZ: NOT FOUND"
    engine = {
        "mrz": {
            "type": mrz.get("mrz_type"),
            "checksum_valid": mrz.get("checksum_valid"),
            "checks": {k: bool(v.get("valid")) for k, v in details.items()},
            "summary": mrz_line,
        },
        "ela": {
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
            "document_type": _DOC_TYPES.get(mrz.get("mrz_type") or mrz.get("document_type")),
            "visa": mrz.get("visa"),
            "licence": mrz.get("licence"),
            "dob": mrz.get("dob"),
            "expiry_date": mrz.get("expiry_date"),
            "is_expired": mrz.get("is_expired"),
        },
        "layers": {
            "ela": ela_public,
            "metadata": metadata,
            "alignment": {k: v for k, v in alignment.items() if k != "path"},
            "liveness": live,
            "mrz": mrz_public,
            "biometric": bio_public,
            "watchlist": {"hit": blacklist_hit is not None, "record": blacklist_hit},
            "multiple_identity": {"hit": bool(duplicates), "matches": duplicates,
                                  "threshold": dup_threshold},
        },
        "media": {
            "document_url": _public_url(doc_path),
            "aligned_url": _public_url(read_path) if alignment.get("applied") else None,
            "selfie_url": _public_url(selfie_path),
            "ela_heatmap_url": ela_public["heatmap_url"],
        },
        "engine": engine,
        "timings": timings,
        "processing_time_ms": processing_ms,
        "disclaimer": "Synthetic demo. MRZ check digits prove internal consistency only; "
                      "decisions require officer review.",
    }
    payload["layers"]["quality"] = quality
    _REPORTS.put(scan_id, payload)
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


@app.get("/api/logs")
def logs(limit: int = Query(15, ge=1, le=200)) -> Dict[str, Any]:
    return {"metrics": database.get_scan_metrics(), "scans": database.get_recent_scans(limit)}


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
