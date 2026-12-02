# VeriBorder AI — [P29] AI-Based Fake Identity & Document Screening System

Team D's border screening terminal: a FastAPI backend with a 4-layer screening pipeline and a dark tactical
web console. Everything runs on classical computer vision (OpenCV, NumPy, Pillow, Tesseract, `mrz`), with no
deep-learning runtimes, so it fits Render's 512 MB free tier.

| Layer | What it does |
|---|---|
| L1 ELA forensics | Re-saves the document at JPEG Q90 and maps the compression error. Spliced patches glow on a JET heatmap. |
| L2 OCR + MRZ | Tesseract reads the TD3 MRZ and every ICAO 9303 check digit is recomputed. Non-MRZ IDs use a regex fallback. |
| L3 Biometrics | Haar face detection, eye alignment and a 128-D LBP + structural signature, compared by cosine similarity. |
| L4 Risk verdict | Combines all layers, the watchlist and the multiple-identity check into a 0–100 trust score and a verdict. |

Verdicts: **CLEAR** (score ≥ 75, no critical flags), **FLAG** (45–74), **REJECT** (< 45 or any critical alert:
watchlist hit, MRZ forgery, biometric mismatch, multiple identities, expired document).

## Project layout
```
app.py               FastAPI app (API + static console)
verifier.py          4-layer screening pipeline
database.py          SQLite watchlist + scan history (border_security.db)
generate_samples.py  synthetic passports and selfies -> sample_docs/
static/              index.html, style.css, app.js (officer console)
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
python generate_samples.py               # creates ./sample_docs
uvicorn app:app --reload --port 10000    # open http://127.0.0.1:10000
```
Or with Docker:
```bash
docker build -t veriborder .
docker run -p 10000:10000 veriborder
```

## Demo test cases
Click a button in the **QUICK DEMO PRESETS** bar (01 DOCUMENT ACQUISITION panel), or send them with curl. The server generates `sample_docs/` on startup if it is missing.

| Document | Selfie | Expected |
|---|---|---|
| 01_valid_passport.jpg | 01_matching_selfie.jpg | CLEAR |
| 02_tampered_dob_passport.jpg | 02_matching_selfie.jpg | REJECT (MRZ checksum + ELA tampering) |
| 03_blacklisted_passport.jpg | 03_matching_selfie.jpg | REJECT (Interpol red notice) |
| 04_expired_passport.jpg | 04_matching_selfie.jpg | REJECT (expired document) |
| 01_valid_passport.jpg | 05_impersonator_selfie.jpg | REJECT (biometric mismatch) |
| 06_alias_passport.jpg | 01_matching_selfie.jpg | REJECT (multiple identities, scan 01 first) |

After case 06, the 01 face is on record under two passport numbers, so re-running 01 also raises
MULTIPLE IDENTITY. Press **RESET DEMO LOGS** (or `DELETE /api/logs`) between demo runs.

```bash
curl -F document_image=@sample_docs/01_valid_passport.jpg \
     -F live_selfie=@sample_docs/01_matching_selfie.jpg \
     http://127.0.0.1:10000/api/screen
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Officer console |
| POST | `/api/screen` | `document_image` + `live_selfie` (multipart) → full JSON telemetry |
| GET | `/api/logs` | Recent scans + counters (total, cleared, flagged, rejected) |
| DELETE | `/api/logs` | Reset scan history |
| GET | `/api/blacklist` | Watchlist entries |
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
- The face signature is a lightweight classical descriptor tuned on synthetic faces, not a trained
  face-recognition model.
- All people, document numbers and watchlist entries are fictional.
