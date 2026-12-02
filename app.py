"""
VeriBorder AI - FastAPI service
===============================

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000

Render (free tier) start command:
    docker (see Dockerfile / render.yaml), listening on port 10000

Endpoints
---------
GET    /               officer console (static/index.html)
POST   /api/screen     run the 4-layer pipeline on document_image + live_selfie
GET    /api/logs       recent scan history + live terminal metrics
DELETE /api/logs       clear scan history (demo reset)
GET    /api/blacklist  active watchlist entries
GET    /api/health     liveness probe
GET    /samples/...    synthetic test documents (auto-generated on startup if missing)
"""

from __future__ import annotations

import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

import database
import verifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.environ.get("VERIBORDER_UPLOADS", os.path.join(BASE_DIR, "uploads"))
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_docs")
MAX_UPLOAD_BYTES = int(os.environ.get("VERIBORDER_MAX_UPLOAD_MB", "12")) * 1024 * 1024
MAX_STORED_UPLOADS = int(os.environ.get("VERIBORDER_MAX_STORED_UPLOADS", "300"))
DUPLICATE_FACE_THRESHOLD = float(os.environ.get("VERIBORDER_DUPLICATE_THRESHOLD", "0.82"))
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"}
FORMAT_EXT = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}

REQUIRED_SAMPLES = (
    "01_valid_passport.jpg", "01_matching_selfie.jpg",
    "02_tampered_dob_passport.jpg", "02_matching_selfie.jpg",
    "03_blacklisted_passport.jpg", "03_matching_selfie.jpg",
    "04_expired_passport.jpg", "04_matching_selfie.jpg",
    "05_impersonator_selfie.jpg", "06_alias_passport.jpg",
)

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


def ensure_sample_docs() -> None:
    """Create sample_docs/ with generate_samples.py when it is missing or incomplete."""
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    missing = [f for f in REQUIRED_SAMPLES if not os.path.isfile(os.path.join(SAMPLES_DIR, f))]
    if not missing:
        return
    try:
        import generate_samples

        generate_samples.generate(SAMPLES_DIR)
        print(f"[VeriBorder] Generated synthetic samples in {SAMPLES_DIR}")
    except Exception as exc:  # noqa: BLE001 - the API must still start without demo files
        print(f"[VeriBorder] WARNING: could not generate samples ({exc}); demo presets disabled")


ensure_sample_docs()

PLACEHOLDER_INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VeriBorder AI</title></head>
<body style="font-family:system-ui;background:#0b1220;color:#e2e8f0;padding:24px">
<h1>VeriBorder AI</h1><p>Backend is running. API docs: <a style="color:#7dd3fc" href="/docs">/docs</a></p>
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
# Synthetic test documents for the QUICK DEMO PRESETS bar, served at /samples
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
        return FileResponse(index_path, media_type="text/html")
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
    }


@app.post("/api/screen")
def screen(
    document_image: UploadFile = File(..., description="Passport / ID data page image"),
    live_selfie: UploadFile = File(..., description="Live webcam capture of the traveller"),
) -> JSONResponse:
    """Run all four screening layers and log the decision to SQLite."""
    t0 = time.perf_counter()
    scan_id = "SCN-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:8].upper()

    doc_path = _save_upload(document_image, "document", scan_id)
    selfie_path = _save_upload(live_selfie, "selfie", scan_id)
    ela_path = os.path.join(UPLOAD_DIR, f"{scan_id}_ela.jpg")
    timings: Dict[str, float] = {}

    # Layer 1 - Error Level Analysis
    t = time.perf_counter()
    try:
        ela = verifier.perform_ela_forensics(doc_path, ela_path)
    except Exception as exc:  # noqa: BLE001 - one layer failing must not kill the scan
        ela = {"tampered": False, "anomaly_percent": 0.0, "integrity_score": 0.0,
               "suspicious_regions": [], "error": f"ELA failed: {exc}", "note": "ELA unavailable"}
    timings["ela_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 2 - MRZ OCR + checksums
    t = time.perf_counter()
    try:
        mrz = verifier.extract_and_verify_mrz(doc_path)
    except Exception as exc:  # noqa: BLE001
        mrz = {"mrz_found": False, "ocr_ok": False, "ocr_error": f"MRZ layer failed: {exc}",
               "checksum_errors": []}
    timings["mrz_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 3 - Biometrics
    t = time.perf_counter()
    try:
        bio = verifier.verify_biometric_face(doc_path, selfie_path)
    except Exception as exc:  # noqa: BLE001
        bio = {"face_matched": False, "status": "ERROR", "similarity": 0.0, "confidence": 0.0,
               "face_signature": [], "error": f"Biometric layer failed: {exc}",
               "document_face": {"detected": False}, "selfie_face": {"detected": False}}
    timings["biometric_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Database intelligence
    t = time.perf_counter()
    doc_number = mrz.get("doc_number")
    blacklist_hit = database.check_blacklist(doc_number) if doc_number else None
    duplicates = database.check_multiple_identities(
        doc_number, bio.get("face_signature") or None, threshold=DUPLICATE_FACE_THRESHOLD
    ) if doc_number else []
    timings["database_ms"] = round((time.perf_counter() - t) * 1000, 1)

    # Layer 4 - Verdict
    risk = verifier.compute_risk_verdict(ela, mrz, bio, blacklist_hit, duplicates)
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

    processing_ms = round((time.perf_counter() - t0) * 1000, 1)
    ela_public = {k: v for k, v in ela.items() if k != "heatmap_path"}
    ela_public["heatmap_url"] = _public_url(ela_path) if os.path.exists(ela_path) else None
    mrz_public = {k: v for k, v in mrz.items() if k != "raw_text"}
    mrz_public["raw_ocr_excerpt"] = (mrz.get("raw_text") or "")[:400]
    bio_public = {k: v for k, v in bio.items() if k not in ("document_face_signature",)}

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
            "dob": mrz.get("dob"),
            "expiry_date": mrz.get("expiry_date"),
            "is_expired": mrz.get("is_expired"),
        },
        "layers": {
            "ela": ela_public,
            "mrz": mrz_public,
            "biometric": bio_public,
            "watchlist": {"hit": blacklist_hit is not None, "record": blacklist_hit},
            "multiple_identity": {"hit": bool(duplicates), "matches": duplicates,
                                  "threshold": DUPLICATE_FACE_THRESHOLD},
        },
        "media": {
            "document_url": _public_url(doc_path),
            "selfie_url": _public_url(selfie_path),
            "ela_heatmap_url": ela_public["heatmap_url"],
        },
        "timings": timings,
        "processing_time_ms": processing_ms,
        "disclaimer": "Synthetic demo. MRZ check digits prove internal consistency only; "
                      "decisions require officer review.",
    }
    return JSONResponse(payload)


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
def blacklist() -> Dict[str, Any]:
    entries = database.get_blacklist()
    return {"count": len(entries), "entries": entries}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), workers=1)
