"""VeriBorder AI: Flask web server and the 6-stage screening pipeline.

    python app.py                                             # local development
    gunicorn app:app --workers 1 --threads 2 --timeout 120    # production
"""

import hashlib
import hmac
import io
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from urllib.parse import unquote

import cv2
from flask import Flask, Request, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

import db
import generate_specimens
from forensics import skipped
from forensics.ela_exif import TITLE as ELA_TITLE, screen_forensics
from forensics.face_liveness import TITLE as FACE_TITLE, load_models, screen_face
from forensics.ocr_mrz import TITLE as OCR_TITLE, screen_general_id, screen_passport, tesseract_version
from forensics.pdf_report import build_report
from forensics.quality import ImageError, check_quality, decode_upload, deskew
from forensics.scoring import compute_verdict, watchlist_module

cv2.setNumThreads(1)        # the free tier has a fraction of one core; more threads only cost RAM


class InMemoryRequest(Request):
    """Flask normally writes uploads over 500 KB to a temporary file. Keep them in RAM instead."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


app = Flask(__name__)
app.request_class = InMemoryRequest
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("VERIBORDER_MAX_UPLOAD_MB", "16")) * 1024 * 1024
app.json.sort_keys = False

# Signs screening results, so /api/report cannot be used to print a self-made "REAL" certificate.
SECRET = (os.environ.get("VERIBORDER_SECRET") or secrets.token_hex(32)).encode()
# Optional: when set, changing the watchlist needs this value in the X-Admin-Key header.
ADMIN_KEY = os.environ.get("VERIBORDER_ADMIN_KEY", "")

pipeline_lock = threading.Lock()        # one screening at a time keeps the RAM peak predictable
specimen_lock = threading.Lock()
db.init_db()


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(document_bytes, selfie_bytes, mode):
    """Run all stages in RAM and return the JSON result."""
    started = time.perf_counter()
    now = datetime.now(timezone.utc)
    modules, heatmap, number = [], None, ""
    fields = {"name": "", "document_number_masked": "", "date_of_birth": "", "expiry_date": "", "nationality": ""}

    # Stage 1: decode, straighten, check the quality.
    picture, native_size = decode_upload(document_bytes)
    frames = [decode_upload(data)[0] for data in selfie_bytes]
    picture, deskew_note = deskew(picture)
    quality = check_quality(picture, native_size, deskew_note)
    advice = quality.pop("advice")
    modules.append(quality)

    if advice:
        # The photo is too poor. Judging it anyway would accuse honest people, so stop here.
        reason = "Not run, because the photo has to be taken again first."
        modules += [skipped("ocr_mrz", OCR_TITLE, reason), skipped("ela_exif", ELA_TITLE, reason),
                    skipped("face", FACE_TITLE, reason), skipped("watchlist", "Watchlist", reason)]
    else:
        # Stage 2: read the text and verify it.
        screen_text = screen_passport if mode == "passport" else screen_general_id
        text_result, fields, number = screen_text(picture, now.date())
        modules.append(text_result)
        # Stage 3: pixel and metadata forensics, on the original bytes.
        forensic_result, heatmap = screen_forensics(document_bytes, now.replace(tzinfo=None))
        modules.append(forensic_result)
        # Stage 4: face and liveness.
        modules.append(screen_face(picture, frames))
        # Stage 5: the watchlist. The full number is used here and then forgotten.
        modules.append(watchlist_module(number, db.find_on_watchlist(number)))

    verdict = compute_verdict(modules)
    db.log_screening(mode, verdict["verdict"], verdict["trust_score"], fields["document_number_masked"])
    return {
        "screening_id": secrets.token_hex(6).upper(),
        "screened_at": now.isoformat(timespec="seconds"),
        "mode": mode,
        **verdict,
        "advice": advice,
        "fields": fields,
        "modules": modules,
        "ela_heatmap": heatmap,
        "privacy": {"processed_in": "RAM only", "images_stored": False,
                    "audit_log": "masked entry" if db.AUDIT_ENABLED else "off"},
        "processing_ms": int((time.perf_counter() - started) * 1000),
    }


def sign(result):
    """HMAC-SHA256 over the result. Anyone who changes a character needs our secret to re-sign it."""
    def normal(value):
        # A browser writes 1.0 as 1. Treat both the same, or its copy would not verify.
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, dict):
            return {k: normal(v) for k, v in value.items()}
        return [normal(v) for v in value] if isinstance(value, list) else value

    body = {k: v for k, v in result.items() if k != "signature"}
    text = json.dumps(normal(body), sort_keys=True, separators=(",", ":"))
    return hmac.new(SECRET, text.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()


# --------------------------------------------------------------------------- #
# Specimens
# --------------------------------------------------------------------------- #
def load_specimens():
    """The specimen list. The Docker build creates the files; a local run creates them on first use."""
    path = os.path.join(generate_specimens.OUT_DIR, "manifest.json")
    with specimen_lock:
        if not os.path.exists(path):
            return generate_specimens.generate()
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    """200 when the server can screen documents, 503 when Tesseract or the database is missing."""
    tesseract = tesseract_version()
    try:
        entries = len(db.list_watchlist())
    except Exception:
        entries = None
    healthy = tesseract is not None and entries is not None
    return jsonify({
        "status": "ok" if healthy else "error",
        "tesseract": tesseract or "not installed",
        "opencv": cv2.__version__,
        "face_models": load_models() is not None,
        "database": "ok" if entries is not None else "error",
        "watchlist_entries": entries,
        "watchlist_locked": bool(ADMIN_KEY),
        "audit_log": db.AUDIT_ENABLED,
    }), 200 if healthy else 503


@app.post("/api/screen")
def screen():
    """Form fields: document (file), mode (passport | general), selfie and selfie2 (optional files)."""
    mode = request.form.get("mode", "passport")
    if mode not in ("passport", "general"):
        raise ApiError("The mode must be 'passport' or 'general'.")
    if "document" not in request.files:
        raise ApiError("Please add a photo or scan of the document.")
    document = request.files["document"].read()
    selfies = [data for data in (request.files[key].read() for key in ("selfie", "selfie2")
                                 if key in request.files) if data]
    if not pipeline_lock.acquire(timeout=60):
        raise ApiError("The server is busy with other screenings. Please try again in a minute.", 503)
    try:
        result = run_pipeline(document, selfies, mode)
    except ImageError as error:
        raise ApiError(str(error), 422) from None
    finally:
        pipeline_lock.release()
    result["signature"] = sign(result)
    return jsonify(result)


@app.post("/api/report")
def report():
    """Turn the JSON from /api/screen into a PDF. Changed or invented results are refused."""
    result = request.get_json(silent=True)
    if not isinstance(result, dict) or not isinstance(result.get("signature"), str):
        raise ApiError("Send the complete JSON result from /api/screen.")
    if not hmac.compare_digest(sign(result).encode(), result["signature"].encode("utf-8", "replace")):
        raise ApiError("This result was changed, or the server restarted since the screening. "
                       "Please screen the document again.", 409)
    pdf = build_report(result)
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name="veriborder-report-%s.pdf" % result["screening_id"])


@app.route("/api/watchlist", methods=["GET", "POST", "DELETE"])
def watchlist():
    """GET lists masked entries. POST {number, reason} adds one. DELETE {id} or {number} removes one."""
    if request.method == "GET":
        return jsonify({"entries": db.list_watchlist(), "locked": bool(ADMIN_KEY)})
    # Headers can only carry plain ASCII, so the browser sends the key percent-encoded.
    given_key = unquote(request.headers.get("X-Admin-Key", ""))
    if ADMIN_KEY and not hmac.compare_digest(given_key.encode(), ADMIN_KEY.encode()):
        raise ApiError("Changing the watchlist needs the correct admin key.", 403)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError("Send a JSON object.")
    number = body.get("number")
    if request.method == "POST":
        if not isinstance(number, str):
            raise ApiError("The field 'number' is missing.")
        return jsonify(db.add_to_watchlist(number, body.get("reason"))), 201
    entry_id = body.get("id")
    if type(entry_id) is not int and not isinstance(number, str):
        raise ApiError("Say which entry to remove: 'id' or 'number'.")
    if not db.remove_from_watchlist(entry_id if type(entry_id) is int else None, number):
        raise ApiError("There is no such entry.", 404)
    return jsonify({"removed": True})


@app.get("/api/specimens")
def specimens():
    """The 12 test cases with links to their images."""
    return jsonify({"specimens": [
        {"id": s["id"], "mode": s["mode"], "title": s["title"], "description": s["description"],
         "expected": s["expected"], "document_url": "/api/specimens/" + s["document"],
         "selfie_urls": ["/api/specimens/" + name for name in s["selfies"]]} for s in load_specimens()]})


@app.get("/api/specimens/<filename>")
def specimen_image(filename):
    known = {name for s in load_specimens() for name in [s["document"], *s["selfies"]]}
    if filename not in known:
        raise ApiError("There is no such specimen.", 404)
    return send_from_directory(generate_specimens.OUT_DIR, filename, mimetype="image/jpeg")


# --------------------------------------------------------------------------- #
# Errors and headers
# --------------------------------------------------------------------------- #
@app.errorhandler(ApiError)
def api_error(error):
    return jsonify({"error": error.message}), error.status


@app.errorhandler(db.WatchlistError)
def watchlist_error(error):
    return jsonify({"error": str(error)}), 400


@app.errorhandler(HTTPException)
def http_error(error):
    message = error.description
    if error.code == 413:
        message = "The upload is too large. The limit is %d MB in total." % (app.config["MAX_CONTENT_LENGTH"] >> 20)
    return jsonify({"error": message}), error.code


@app.errorhandler(Exception)
def unexpected_error(error):
    # Log only the type and place. The message of an error could contain text read from a document.
    trace = error.__traceback__
    while trace and trace.tb_next:
        trace = trace.tb_next
    place = "%s:%d" % (os.path.basename(trace.tb_frame.f_code.co_filename), trace.tb_lineno) if trace else "?"
    app.logger.error("%s at %s during %s %s", type(error).__name__, place, request.method, request.path)
    return jsonify({"error": "Something went wrong on the server. Please try again."}), 500


@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; object-src 'none'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"      # browsers must not keep results on disk
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "10000")), threaded=True)
