# VeriBorder AI — [P29] AI-Based Fake Identity & Document Screening System

Team D's identity verification web app: a FastAPI backend with a 4-layer screening pipeline and a clean,
minimal verification flow (upload a document, add a live face photo, get a REAL / FAKE / CHECK AGAIN verdict). Everything runs on classical computer vision (OpenCV, NumPy, Pillow, Tesseract, `mrz`), with no
deep-learning frameworks (no TensorFlow / PyTorch / DeepFace; face matching uses two small ONNX models run by OpenCV's own DNN module), so it fits Render's 512 MB free tier.

| Layer | What it does |
|---|---|
| L0 Image quality | Blur (Laplacian variance of the page, or of the detected face) and lighting (mean grey level, 45–235) are checked first. A blurry, motion-smeared, dark or glared photo returns **CHECK AGAIN — LOW IMAGE QUALITY** instead of a possibly false FAKE. |
| L1 ELA forensics | Re-saves the document at JPEG Q90 and maps the luma compression error. Each 16×16 block's error is compared with blocks of similar edge density (robust median/MAD z-score); a connected cluster of outliers is a spliced region, and a large one (≥ 24 blocks) is a critical forgery alert. The peak/median 32×32 error ratio is reported. |
| L1 Metadata (EXIF) | Pillow `getexif()` + embedded XMP: editing software in Software/CreatorTool (Photoshop, GIMP, Canva, Lightroom, …) and a modification time later than the capture time. Supporting evidence only (MEDIUM/LOW): missing EXIF is normal for webcams and scanners. |
| L2 OCR + MRZ | Tesseract reads the TD3 passport or MRV-A visa MRZ (several binarisations, best check-digit score wins) and every ICAO 9303 7-3-1 check digit is recomputed. Gender comes from the MRZ sex field. For visas, the printed visa type, number of entries, duration of stay and validity window are read by label position and the entry status (valid / not yet valid / expired) is computed. Non-MRZ IDs use a regex fallback. |
| L3 Biometrics | YuNet face detection + SFace 128-D face embedding (OpenCV DNN, models in `models/`), cosine similarity: ≥ 0.50 match, < 0.363 mismatch. Falls back to a Haar + LBP descriptor if the models are missing. |
| L4 Risk verdict | Combines all layers, the watchlist and the multiple-identity check into a 0–100 trust score and a verdict. |

Verdicts: **REAL — IDENTITY VERIFIED** (API `CLEAR`: score ≥ 75, no critical flags), **CHECK AGAIN — MANUAL REVIEW
REQUIRED** (API `FLAG`: 45–74), **FAKE — VERIFICATION FAILED** (API `REJECT`: < 45 or any critical alert: watchlist
hit, MRZ forgery, large ELA splice, biometric mismatch, multiple identities, expired document).

No verdict depends on a file name or a preset: the sample list only tells the UI which two files to upload.
**Technical details → Live engine transparency** shows the raw figures behind each verdict, for example
`MRZ Composite Check: PASS · ELA Peak/Median Ratio: 3.16x · Biometric Cosine Sim: 0.94 · Watchlist Query: 0 hits`.

## Using the web app
1. **Upload document**: drag and drop the passport or ID data page (or click to browse).
2. **Face verification**: switch between **Use webcam** (live camera + Capture) and **Upload photo**.
3. Press **Verify identity**. The result shows the verdict, two or three plain-English reasons, and a
   **Technical details & forensics** section (closed by default) with the extracted data, the original image next
   to its ELA heatmap, the face match percentage and the database checks.
4. **Load test sample** (below the form) fills both steps with one of the ten specimen cases, grouped into
   *Genuine Documents (4)* and *Threat & Forgery Cases (6)*.
   **Download PDF Report** on the result saves a formal record (never downloaded automatically).
   **Watchlist** and **History** in the header open the watchlist and the recent verifications.

## Project layout
```
app.py               FastAPI app (API + static console)
verifier.py          4-layer screening pipeline
database.py          SQLite watchlist + scan history (border_security.db)
generate_samples.py  10 scanned-style SPECIMEN documents + selfies -> sample_docs/ (offline)
portraits/           synthetic StyleGAN faces used by the samples (CC BY-NC 4.0, see ATTRIBUTION.md)
models/              YuNet + SFace ONNX models (MIT / Apache 2.0)
static/              index.html, style.css, app.js (web app, no build step)
Dockerfile           python:3.10-slim + Tesseract, serves on port 10000
render.yaml          Render Blueprint (Docker web service, free plan)
```

## Run locally
```bash
# 1) Tesseract OCR (system package)
#    Ubuntu/Debian: sudo apt-get install tesseract-ocr
#    macOS:         brew install tesseract
#    Windows:       https://github.com/UB-Mannheim/tesseract/wiki (add it to PATH)
pip install -r requirements.txt
python generate_samples.py               # creates ./sample_docs (about 20 s, offline)
uvicorn app:app --reload --port 10000    # open http://127.0.0.1:10000
```
Or with Docker:
```bash
docker build -t veriborder .
docker run -p 10000:10000 veriborder
```

## Demo test cases
Pick one from **Load test sample** in the app, or send them with curl.

| # | Document | Selfie | Expected | Caught by |
|---|---|---|---|---|
| 01 | 01_valid_india_passport.jpg | 01_selfie_valid.jpg | REAL | |
| 02 | 02_valid_uk_passport.jpg | 02_selfie_valid.jpg | REAL | |
| 03 | 03_valid_eu_passport.jpg | 03_selfie_valid.jpg | REAL | |
| 04 | 04_valid_travel_visa.jpg | 01_selfie_valid.jpg | REAL | MRV-A visa for the holder of #01 |
| 05 | 05_tampered_dob_passport.jpg | 02_selfie_valid.jpg | FAKE | MRZ DOB + composite check digits, ELA |
| 06 | 06_swapped_photo_passport.jpg | 06_selfie_holder.jpg | FAKE | Face mismatch, ELA |
| 07 | 07_forged_visa_stamp.jpg | 03_selfie_valid.jpg | FAKE | ELA (spliced stamp) |
| 08 | 08_blacklisted_interpol.jpg | 08_selfie_holder.jpg | FAKE | Watchlist (P89451203) |
| 09 | 09_expired_passport.jpg | 09_selfie_holder.jpg | FAKE | Expired 2022-05-11 |
| 10 | 10_duplicate_identity_passport.jpg | 01_selfie_valid.jpg | FAKE | Multiple identities: run #01 first |

Case 10 shows the same face as #01 under another name and number (N55120984), so it is only caught once #01
has been verified on the server (history resets on every redeploy). A visa or second document of the *same*
person (same date of birth and name) is not flagged.

### How the samples are made
Every document is a fictional "Utopia" (code `UTO`) specimen, marked **SPECIMEN** on the page and in the
microtext. The pages are rendered with guilloché, a ghost portrait, a seal and an OCR-B style MRZ, then
pass through a simulated flatbed scanner (lamp fall-off, colour cast, grain, JPEG Q88). The forgeries are
made the way a forger would: the genuine scan is opened, a patch is pasted (retyped DOB, another face, a stamp
lifted from elsewhere) and the result is exported from the editor at JPEG Q95.

The faces in `portraits/` are synthetic: crops of the StyleGAN teaser image by NVIDIA, which shows people
who do not exist (CC BY-NC 4.0, non-commercial use; see `portraits/ATTRIBUTION.md`). Live selfies are
re-framed, re-lit, noisy copies of the same synthetic face.

```bash
curl -F document_image=@sample_docs/01_valid_india_passport.jpg \
     -F live_selfie=@sample_docs/01_selfie_valid.jpg \
     http://127.0.0.1:10000/api/screen
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web app |
| POST | `/api/screen` | `document_image` + `live_selfie` (multipart) → full JSON telemetry |
| GET | `/api/logs` | Recent scans + counters (total, cleared, flagged, rejected) |
| DELETE | `/api/logs` | Reset scan history |
| GET | `/api/blacklist` | Watchlist entries |
| GET | `/api/report/{scan_id}` | On-demand PDF report (`VeriBorder_Report_<scan_id>.pdf`) of one of the last 60 verifications |
| GET | `/api/samples` | The ten test cases and whether their files are ready |
| GET | `/api/health` | Health probe (used by Render) |
| GET | `/docs` | Interactive API docs |

## Deploy to Render
1. Sign in at https://dashboard.render.com with GitHub.
2. **New → Blueprint**, pick this repository, keep branch `main`, then **Apply**. Render reads `render.yaml`
   and creates the `veriborder-ai` Docker web service on the free plan.
3. The first build takes about 5–8 minutes. When the service shows **Live**, the URL at the top of its page is
   your shareable link (`https://veriborder-ai.onrender.com`, or with a suffix if that name is taken).

Without the Blueprint: **New → Web Service**, choose this repo, set **Runtime: Docker**, **Instance type: Free**,
and **Health Check Path** `/api/health`.

Free-tier notes: the service sleeps after 15 minutes idle, and the next visit takes about a minute to wake it.
SQLite and uploads live on ephemeral disk, so they reset on every redeploy or restart. The webcam needs HTTPS,
which `onrender.com` provides.

## Limits (synthetic demo, not a security system)
- MRZ check digits only prove the MRZ is internally consistent. A forger who recomputes them passes that layer.
- ELA works on digitally edited JPEG files. Camera photos of a physical document weaken it.
- SFace is a compact face-recognition model; it is good enough for a demo, not for border control.
- Names, document numbers and watchlist entries are fictional, and the portraits are synthetic.
