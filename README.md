# VeriBorder AI — [P29] AI-Based Fake Identity & Document Screening System

Team D's identity verification web app: a FastAPI backend with a 4-layer screening pipeline and a clean,
minimal verification flow (upload a document, add a live face photo, get a REAL / FAKE / CHECK AGAIN verdict). Everything runs on classical computer vision (OpenCV, NumPy, Pillow, Tesseract, `mrz`), with no
deep-learning frameworks (no TensorFlow / PyTorch / DeepFace; face matching uses two small ONNX models run by OpenCV's own DNN module), so it fits Render's 512 MB free tier.

| Layer | What it does |
|---|---|
| L0 Auto-alignment | The largest four-cornered document outline (Canny edges, then Otsu) is found and perspective-warped flat before OCR, MRZ and face reading, so a phone photo of a passport on a desk is read like a scan. When the page already fills the frame the original is used. ELA and EXIF always run on the original upload. |
| L0 Image quality | Blur (Laplacian variance of the page, or of the detected face) and lighting (mean grey level, 45–235) are checked first. A blurry, motion-smeared, dark or glared photo returns **CHECK AGAIN — LOW IMAGE QUALITY** instead of a possibly false FAKE. |
| L1 ELA forensics | Re-saves the document at JPEG Q90 and maps the luma compression error. Each 16×16 block's error is compared with blocks of similar edge density (robust median/MAD z-score); a connected cluster of outliers is a spliced region, and a large one (≥ 24 blocks) is a critical forgery alert. The peak/median 32×32 error ratio is reported. |
| L1 Metadata (EXIF) | Pillow `getexif()` + embedded XMP: editing software in Software/CreatorTool (Photoshop, GIMP, Canva, Lightroom, …) and a modification time later than the capture time. A file saved by editing software is a **critical METADATA TAMPER** alert (FAKE); a later modification time alone is LOW; missing EXIF is normal for webcams and scanners. |
| L2 OCR + MRZ | Tesseract reads the TD3 passport, MRV-A visa or TD1 ID-card MRZ (several binarisations, best check-digit score wins) and every ICAO 9303 7-3-1 check digit is recomputed. Gender comes from the MRZ sex field. For visas, the printed visa type, number of entries, duration of stay and validity window are read by label position and the entry status (valid / not yet valid / expired) is computed. EU-format driving licences (numbered fields 1–9, no MRZ) are read by field number, and the 15-character licence number is checked: it must encode the printed surname, initials, birth date and sex (DVLA style) and end in a valid ICAO 7-3-1 check digit. Other IDs use a regex fallback. |
| L3 Biometrics | YuNet face detection + SFace 128-D face embedding (OpenCV DNN, models in `models/`), cosine similarity: ≥ 0.50 match, < 0.363 mismatch. Falls back to a Haar + LBP descriptor if the models are missing. **Webcam liveness**: on Capture the user is asked to move their head slightly; the browser compares frames over 1.2 s and needs ≥ 1.5 % of the face area to change. A static frame (printed photo, screen) raises a HIGH *Liveness / Spoof Warning*. The server re-checks the reported motion against its own threshold. |
| L4 Risk verdict | Combines all layers, the watchlist and the multiple-identity check into a 0–100 trust score and a verdict. |

Verdicts: **REAL — IDENTITY VERIFIED** (API `CLEAR`: score ≥ 75, no critical flags), **CHECK AGAIN — MANUAL REVIEW
REQUIRED** (API `FLAG`: 45–74), **FAKE — VERIFICATION FAILED** (API `REJECT`: < 45 or any critical alert: watchlist
hit, MRZ forgery, large ELA splice, biometric mismatch, multiple identities, expired document, editing software in EXIF, inconsistent licence number).

No verdict depends on a file name or a preset: the sample list only tells the UI which two files to upload.
**Technical details → Live engine transparency** shows the raw figures behind each verdict, for example
`MRZ Composite Check: PASS · ELA Peak/Median Ratio: 3.16x · Biometric Cosine Sim: 0.94 · Watchlist Query: 0 hits`.

## Demo Day build (v16 UI)
- **Portal**: sticky 64 px navbar *Home · Live Scanner · Where It's Used · How It Works · Uses & References · Why VeriBorder* (no extra CTA button); hash URLs (`/#scanner`). Carbon Obsidian dark theme (`#05070B` canvas, `#0B0F19` surfaces, hairline borders), Inter + JetBrains Mono with tabular numbers, square corners everywhere. No faces are drawn anywhere in the UI.
- **Home**: hero with one CTA (*Start Live Scan*) plus a *See How Detection Works* link that scrolls to the showcase; an inspectable specimen console (geometric seal, no portrait, valid ICAO TD3 MRZ, 3.6 s laser scanline, synced 4-row telemetry). Scroll-triggered showcase: an ELA split-reveal over a mock document, a live 7-3-1 mod-10 MRZ check-digit calculation that alternates the genuine birth date (990514 → 2) with a tampered one (990914 → 0 ≠ 2), a sharpness/glare gauge with EXIF traces, and a 128-D embedding comparison with a 94.2 % match bar and liveness status. Then the confidence scale (90–100 Certain, 75–89 Confident, 50–74 Uncertain / Check Again, <50 Forgery / Mismatch Alert), real-world scenarios, an honest-scope list and an FAQ.
- **Why VeriBorder** (`/#compare`): a sourced comparison with Stripe Identity, Veriff, Jumio and Entrust (Onfido), the project's own test results, and what it does not claim. Competitor facts were checked in December 2026; re-check them against the source list before editing. The 500-ID figures (`#accuracy-500`) come from `tests/ACCURACY.md`; update both together.
- **Live Scanner (hybrid theme)**: dark page head, then a light workspace (`#FFFFFF` cards on `#EEF2F7`, `#CBD5E1`/`#E2E8F0` borders, `#0F172A` headings). Toolbar with the document-mode toggle, *Privacy Shield: ON* switch and RAM-only badge, *Load Test Sample (15)* grouped *Genuine Documents* / *Forged / Tampered* (each sample switches the document mode it needs), Watchlist and Audit History. While `/api/screen` runs: a cobalt scanline over the document preview and one indeterminate bar, "Running 4-layer forensic & biometric inspection...".
- **Verdict**: REAL 90–100 *Certain Match*, REAL 75–89 *Confident Match*, CHECK AGAIN *Uncertain — Retake*, FAKE *Forgery Alert*, with an animated trust score. Then *Biometric Comparison* (portrait vs live capture, similarity bar with the pass threshold, liveness status), *Pixel Tamper Forensics* (document vs ELA heatmap with an explanation), the Extracted Identity Profile, findings, a Technical Telemetry drawer and Download PDF Report.
- **Motion**: cursor-tracking border spotlight on cards, staggered entrances on scroll and view switch, pipeline pulses, sheen on primary buttons, trust-score count-up. All disabled under `prefers-reduced-motion`.
- **Speed (about 1.4 s per specimen scan on a 4-core test machine, slowest about 2 s)**: every upload is decoded once and shrunk so its longest side is 1000 px (`cv2.INTER_AREA`) before alignment, quality, OCR and face matching. OCR is one Tesseract pass (`--oem 1 --psm 6`); only when an ICAO check digit fails is MRZ line 2 re-read once at its fixed glyph pitch. OCR runs in a worker thread in parallel with ELA and face matching. `GET /api/health` returns `{"status": "ok"}` and the Home page pings it on load to wake a sleeping Render instance.
- **ELA keeps the original JPEG grid** for scans up to 4.2 MP (resampling would erase the compression evidence of a splice); larger phone photos are reduced to 1000 px inside the JPEG decoder. The heatmap shown in the UI is rendered at 640 px.
- **Document mode**: *Passport (MRZ Check)* runs full ICAO 9303 math. *General Photo ID (DL / College ID / PAN)* never penalises a missing MRZ, reads Name, DOB, ID number (labelled numbers, PAN, Indian DL, Aadhaar-style, VTU USN) and Valid Thru from the printed card, and uses a calibrated "camera" ELA profile (stronger outliers, larger clusters, laminate glare ignored). An expired photo ID is CHECK AGAIN, not FAKE. A passport-mode upload without an MRZ is scored the same way.
- **Privacy Shield (on by default)**: `privacy_mode=true` processes both images in memory only (nothing written to `uploads/`), masks ID numbers everywhere in the response and PDF (`XXXX-XXXX-4821`), and stores only an anonymous audit row in SQLite (verdict, score, check codes; no name, number, dates or face vector). Duplicate-identity detection between Privacy Shield scans uses a RAM-only index (salted hash of the number + face vector, 1 h expiry, lost on restart).
- **Visual proof** on the verdict: Panel A, ID portrait vs live capture with the match %; Panel B, uploaded document vs ELA tamper view. Images are returned inline (`proof` in the API response).
- **Tests**: `python tests/verify_demo.py` (in-process) or `python tests/verify_demo.py --base-url https://veriborder-ai.onrender.com --max-seconds 8` checks health, all 15 specimens (each in its own document mode), a synthetic no-MRZ college ID with Privacy Shield, and watchlist add/delete.

## Using the web app
1. **Upload document**: drag and drop the passport or ID data page (or click to browse).
2. **Live face**: switch between **Use Webcam** (live camera + Capture, with a head-movement liveness check) and **Upload Selfie**.
3. Press **Verify Identity**. The result shows the verdict banner with its confidence tier and trust score, the face
   match and tamper proof panels, the extracted identity fields, plain-English reasons, and a **Technical Telemetry**
   section (closed by default) with the engine figures, ELA heatmap, face match meter and database checks.
4. **Load Test Sample** (in the scanner control strip) fills both steps with one of the fifteen specimen cases, grouped into
   *Genuine Documents (5)* and *Forged / Tampered (10)*, and selects the document mode the case needs.
   **Download PDF Report** on the result saves a formal record (never downloaded automatically).
   **Watchlist** and **Audit History** in the scanner control strip open the watchlist and the recent verifications. Document numbers can be added to
   and removed from the watchlist in its dialog.

## Project layout
```
app.py               FastAPI app (API + static console)
verifier.py          4-layer screening pipeline
database.py          SQLite watchlist + scan history (border_security.db)
generate_samples.py  15 scanned-style SPECIMEN documents + selfies -> sample_docs/ (offline)
portraits/           synthetic StyleGAN faces used by the samples (CC BY-NC 4.0, see ATTRIBUTION.md)
models/              YuNet + SFace ONNX models (MIT / Apache 2.0)
static/              index.html, style.css, app.js (web app, no build step)
tests/               verify_demo.py (end-to-end checks) + general_id_specimen.py (synthetic no-MRZ ID)
Dockerfile           python:3.10-slim + Tesseract, serves on port 10000
pages.py             Page addresses, titles, sitemap, service worker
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
| 01 | 01_valid_india_passport.jpg | 01_selfie_valid.jpg | REAL | TD3 MRZ |
| 02 | 02_valid_uk_passport.jpg | 02_selfie_valid.jpg | REAL | TD3 MRZ |
| 03 | 03_valid_schengen_visa.jpg | 01_selfie_valid.jpg | REAL | MRV-A visa for the holder of #01 |
| 04 | 04_valid_national_id.jpg | 04_selfie_valid.jpg | REAL | TD1 ID card (front + back), composite check digit |
| 05 | 05_valid_driving_license.jpg | 05_selfie_valid.jpg | REAL | Licence number encoding + check digit |
| 06 | 06_tampered_dob_passport.jpg | 02_selfie_valid.jpg | FAKE | MRZ DOB + composite check digits, ELA, EXIF |
| 07 | 07_swapped_photo_passport.jpg | 07_selfie_holder.jpg | FAKE | Face mismatch, ELA, EXIF |
| 08 | 08_forged_visa_stamp.jpg | 04_selfie_valid.jpg | FAKE | ELA (spliced stamp), EXIF |
| 09 | 09_metadata_edited_passport.jpg | 02_selfie_valid.jpg | FAKE | Metadata tamper (Adobe Photoshop in EXIF) |
| 10 | 10_blacklisted_passport.jpg | 10_selfie_holder.jpg | FAKE | Watchlist (P89451203) |
| 11 | 11_expired_passport.jpg | 11_selfie_holder.jpg | FAKE | Expired 2022-05-11 |
| 12 | 12_duplicate_identity_passport.jpg | 01_selfie_valid.jpg | FAKE | Multiple identities: run #01 first |
| 13 | 13_cloned_specimen_passport.jpg | 13_selfie_impostor.jpg | FAKE | Cloned specimen Z4829104: portrait swapped and birth month retyped 05 → 09; MRZ check digit, ELA, EXIF (GIMP) |
| 14 | 14_forged_crew_travel_id.jpg | 14_selfie_holder.jpg | FAKE | Forged crew travel ID (Frank Abagnale-inspired label): watchlist C19630417 "REVOKED / FORGED CREDENTIAL", EXIF (Photoshop) |
| 15 | 15_fake_driving_licence.jpg | 15_selfie_holder.jpg | FAKE | Fake driving licence (McLovin-inspired label), **General Photo ID** mode: licence number encodes 1981 not the printed 1990 birth date, spliced portrait (ELA), EXIF |

Case 12 shows the same face as #01 under another name and number (N55120984), so it is only caught once #01
has been verified on the server (history resets on every redeploy). A visa or second document of the *same*
person (same date of birth and name) is not flagged.

Cases 13–15 are "real-world inspired": the names in the dropdown only describe the kind of fraud. The documents
themselves are fictional Utopia (UTO) SPECIMEN documents with fictional holders and synthetic StyleGAN faces, never
a real person's or film character's likeness. Their selfies use faces that no genuine case uses, so scanning them
never makes a genuine case fail as a duplicate identity.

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
| POST | `/api/screen` | `document_image` + `live_selfie` (multipart; optional `liveness` JSON from the webcam, `doc_mode` = `passport` / `general`, `privacy_mode` = `true` / `false`) → full JSON telemetry + inline `proof` images |
| GET | `/api/logs` | Recent scans + counters (total, cleared, flagged, rejected) |
| DELETE | `/api/logs` | Reset scan history |
| GET | `/api/watchlist` | Watchlist entries (alias `/api/blacklist`) |
| POST | `/api/watchlist` | Add an entry: JSON `{"doc_number", "reason", "alert_level": RED/ORANGE/YELLOW}` → 201 |
| DELETE | `/api/watchlist/{doc_number}` | Remove an entry (404 if not listed) |
| GET | `/api/report/{scan_id}` | On-demand PDF report (`VeriBorder_Report_<scan_id>.pdf`) of one of the last 60 verifications |
| GET | `/api/samples` | The twelve test cases and whether their files are ready |
| GET | `/api/health` | `{"status": "ok"}` wake-up / health probe (`?full=true` adds engine diagnostics) |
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

## Page addresses, search and phone install
- Every page has its own address: `/`, `/scanner`, `/where-used`, `/how-it-works`, `/uses-refs`, `/why-veriborder`, `/privacy`.
  They all come from `static/index.html`. `pages.py` gives each one its title and description (from the `data-*`
  attributes on its `<div class="view">`), and builds `/robots.txt` and `/sitemap.xml`.
- **Google Search Console:** choose "URL prefix", then the "HTML tag" method. Put only the `content` code in the
  Render environment variable `VERIBORDER_GOOGLE_VERIFICATION`, redeploy, press Verify, then submit `sitemap.xml`.
- **Own domain:** set `VERIBORDER_SITE_URL` (for example `https://www.example.com`).
- **Install:** `static/manifest.webmanifest` and `static/sw.js` make the site installable. The service worker saves
  only the site's own pages, styles and icons, never uploads, results, history or the watchlist.
- When you change `style.css`, `app.js` or a page, raise `?v=` in `index.html`; the service worker uses the same number.
- Audit History is public, so `/api/logs` returns initials, a masked ID number and a shortened scan id.
- Tests: `python tests/verify_site.py`. Set `OMP_THREAD_LIMIT=1` when running tests outside Docker.

## Limits (synthetic demo, not a security system)
- MRZ check digits only prove the MRZ is internally consistent. A forger who recomputes them passes that layer.
- ELA works on digitally edited JPEG files. Camera photos of a physical document weaken it.
- SFace is a compact face-recognition model; it is good enough for a demo, not for border control.
- Names, document numbers and watchlist entries are fictional, and the portraits are synthetic.
- Liveness is measured in the browser from frame motion. It stops a held-up photo, but a determined attacker
  could replay a video or fake the request; real systems use server-side challenge-response or depth sensing.
- The watchlist API has no login: anyone with the link can add or remove entries, and changes reset on redeploy.
- Any editor-tagged export (including a harmless Lightroom export) is treated as FAKE by design.
