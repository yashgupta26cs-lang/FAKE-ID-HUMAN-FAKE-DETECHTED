# VeriBorder AI — [P29] AI-Based Fake Identity & Document Screening System

Team D's identity verification web app: a FastAPI backend with a 4-layer screening pipeline and a clean,
minimal verification flow (upload a document, add a live face photo, get a REAL / FAKE / CHECK AGAIN verdict). Everything runs on classical computer vision (OpenCV, NumPy, Pillow, Tesseract, `mrz`), with no
deep-learning runtimes, so it fits Render's 512 MB free tier.

| Layer | What it does |
|---|---|
| L1 ELA forensics | Re-saves the document at JPEG Q90 and maps the compression error. Spliced patches glow on a JET heatmap. |
| L2 OCR + MRZ | Tesseract reads the TD3 MRZ and every ICAO 9303 check digit is recomputed. Non-MRZ IDs use a regex fallback. |
| L3 Biometrics | Haar face detection, eye alignment and a 128-D LBP + structural signature, compared by cosine similarity. |
| L4 Risk verdict | Combines all layers, the watchlist and the multiple-identity check into a 0–100 trust score and a verdict. |

Verdicts: **REAL — IDENTITY VERIFIED** (API `CLEAR`: score ≥ 75, no critical flags), **CHECK AGAIN — MANUAL REVIEW
REQUIRED** (API `FLAG`: 45–74), **FAKE — VERIFICATION FAILED** (API `REJECT`: < 45 or any critical alert: watchlist
hit, MRZ forgery, biometric mismatch, multiple identities, expired document).

## Using the web app
1. **Upload document**: drag and drop the passport or ID data page (or click to browse).
2. **Face verification**: switch between **Use webcam** (live camera + Capture) and **Upload photo**.
3. Press **Verify identity**. The result shows the verdict, two or three plain-English reasons, and a
   **Technical details & forensics** section (closed by default) with the extracted data, the original image next
   to its ELA heatmap, the face match percentage and the database checks.
4. **Load test sample** (below the form) fills both steps with one of the five specimen cases.
   **Watchlist** and **History** in the header open the watchlist and the recent verifications.

## Project layout
```
app.py               FastAPI app (API + static console)
verifier.py          4-layer screening pipeline
database.py          SQLite watchlist + scan history (border_security.db)
generate_samples.py  specimen passports + selfies from portrait photos -> sample_docs/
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
python generate_samples.py               # downloads 4 portraits, creates ./sample_docs
uvicorn app:app --reload --port 10000    # open http://127.0.0.1:10000
```
Or with Docker:
```bash
docker build -t veriborder .
docker run -p 10000:10000 veriborder
```

## Demo test cases
Pick one from **Load test sample** in the app, or send them with curl.

| Test sample | Document | Selfie | Expected |
|---|---|---|---|
| Valid Passport | 01_valid_passport.jpg | 01_matching_selfie.jpg | REAL |
| Tampered DOB | 02_tampered_dob_passport.jpg | 01_matching_selfie.jpg | FAKE (MRZ checksum + ELA edit) |
| Blacklisted ID | 03_blacklisted_passport.jpg | 03_matching_selfie.jpg | FAKE (watchlist: P89451203) |
| Expired Document | 04_expired_passport.jpg | 04_matching_selfie.jpg | FAKE (expired 2022-05-11) |
| Impersonator Face | 01_valid_passport.jpg | 05_impersonator_selfie.jpg | FAKE (biometric mismatch) |

### Where the sample faces come from
`generate_samples.py` draws no faces. It downloads four portrait photos from
[randomuser.me](https://randomuser.me) (`women/44`, `men/32`, `men/75`, `women/68`), places them on a
specimen data page of the fictional state "Utopia" (code `UTO`), and makes each "live selfie" by re-framing,
re-lighting and adding sensor noise to the same photo. The Docker build runs it; if the download fails there,
the app retries in the background at startup (`GET /api/samples` reports `generating` / `ready` /
`unavailable`). The photos are not stored in this repository.

randomuser.me photos show real people. The site offers them for placeholder/demo use, but it does not give
a clear licence for redistribution, so check that this fits how you publish the project (for example, the
"Blacklisted ID" sample puts one of these faces on a fictional watchlist entry). To use your own images,
put `women_44.jpg`, `men_32.jpg`, `men_75.jpg` and `women_68.jpg` in a folder and run
`python generate_samples.py --portraits that_folder`.

```bash
curl -F document_image=@sample_docs/01_valid_passport.jpg \
     -F live_selfie=@sample_docs/01_matching_selfie.jpg \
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
| GET | `/api/samples` | The five test cases and whether their files are ready |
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
- The face signature is a lightweight classical descriptor, not a trained face-recognition model. The sample
  selfies are edited copies of the document photo, so they match at about 99%; a real webcam photo of the
  same person scores lower and may land in CHECK AGAIN.
- Names, document numbers and watchlist entries are fictional. The sample portraits are real photos from
  randomuser.me (see above).
