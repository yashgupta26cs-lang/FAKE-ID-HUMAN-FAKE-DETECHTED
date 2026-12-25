# VeriBorder AI (Flask)

Screens identity documents for forgery and compares the portrait with a live face. One Flask
process, no GPU, no external service, made for Render's free plan (512 MB RAM).

| Verdict | Trust Score | Meaning |
|---|---|---|
| **REAL** | 75 to 100 | No check found a problem |
| **CHECK AGAIN** | 50 to 74 | Retake the photo, or let a person look |
| **FAKE** | 0 to 49 | Positive evidence of fraud, send to manual inspection |

## Run it on your computer

You need Python 3.11 or newer and Tesseract.

```bash
# 1. Tesseract
sudo apt-get install -y tesseract-ocr                    # Ubuntu, Debian
brew install tesseract                                   # macOS
winget install -e --id UB-Mannheim.TesseractOCR          # Windows, then add its folder to PATH

# 2. The app (inside this folder)
python3 -m venv .venv
source .venv/bin/activate                                # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_specimens.py
python app.py                                            # open http://localhost:10000
```

Check it from a second terminal:

```bash
curl http://localhost:10000/api/health
# {"status":"ok","tesseract":"5.3.4","opencv":"4.12.0","face_models":true,"database":"ok",...}

curl -F mode=passport -F document=@specimens/05_document.jpg http://localhost:10000/api/screen -o result.json
curl -H "Content-Type: application/json" -d @result.json http://localhost:10000/api/report -o report.pdf
```

Run the tests: `python -m unittest -v`

Run it as on the server (Linux, macOS):

```bash
gunicorn app:app --bind 0.0.0.0:10000 --workers 1 --threads 2 --timeout 120
```

Or with Docker:

```bash
docker build -t veriborder-flask .
docker run --rm -p 10000:10000 --memory 512m veriborder-flask
```

## Deploy to Render

1. Push the code to GitHub.
2. In the Render dashboard choose **New > Blueprint** and pick the repository.
3. Choose the branch that holds this folder, and set **Blueprint Path** to
   `veriborder-flask/render.yaml`.
4. Render asks for `VERIBORDER_ADMIN_KEY`. Choose a password: without it, any visitor can change the
   watchlist.
5. When the deploy is live:

```bash
curl https://YOUR-SERVICE.onrender.com/api/health
```

If you move this folder into a repository of its own, delete the `rootDir` line in `render.yaml`.

Two things to know about the free plan: the service sleeps after 15 minutes without visitors and needs
about a minute to wake up, and its disk is wiped at every restart, so watchlist entries you added are
lost and the three seed entries return.

## The six stages

| Stage | File | What it does |
|---|---|---|
| 1 | `forensics/quality.py` | Decodes in RAM, resizes to 1000 px, straightens, measures blur and glare |
| 2 | `forensics/ocr_mrz.py` | Reads the text, verifies the ICAO 9303 check digits or the logic of the dates |
| 3 | `forensics/ela_exif.py` | Error Level Analysis at Q = 90, metadata audit |
| 4 | `forensics/face_liveness.py` | Face comparison, two-frame liveness |
| 5 | `forensics/scoring.py`, `db.py` | Watchlist, Trust Score, verdict |
| 6 | `forensics/pdf_report.py` | PDF Audit Report |

`app.py` connects them, `generate_specimens.py` draws the 12 test documents. The comments explain why
each calculation works.

### How the score is made

Each stage has a weight: quality 10, text and MRZ 35, pixels and metadata 25, face 15, watchlist 15.
Skipped stages are left out, so a scan without a selfie loses nothing. Then the strongest finding sets
an upper limit: a broken check digit 30, a watchlist hit 15, an expired document 60, and so on (see
`CEILINGS` in `scoring.py`). Without this, four good stages would outvote one proven forgery.

## API

| Method and path | Purpose |
|---|---|
| `GET /` | Web page |
| `GET /api/health` | 200 when ready, 503 when Tesseract or the database is missing |
| `POST /api/screen` | Form fields `document`, `mode` (`passport` or `general`), optional `selfie`, `selfie2` |
| `POST /api/report` | The unchanged JSON from `/api/screen`, returns a PDF |
| `GET /api/watchlist` | Entries with masked numbers |
| `POST /api/watchlist` | `{"number": "UT1234567", "reason": "..."}` |
| `DELETE /api/watchlist` | `{"id": 4}` or `{"number": "UT1234567"}` |
| `GET /api/specimens` | The 12 test specimens and links to their images |

Results are signed. `/api/report` refuses a result that was edited, so nobody can print a REAL report
for a document that failed.

## Settings (environment variables)

| Name | Default | Meaning |
|---|---|---|
| `VERIBORDER_SECRET` | random at start | Signs results. Set it so that reports still work after a restart |
| `VERIBORDER_ADMIN_KEY` | empty | When set, changing the watchlist needs this key |
| `VERIBORDER_AUDIT_LOG` | `0` | `1` stores time, mode, verdict, score and masked number |
| `VERIBORDER_DB` | `veriborder.db` | Path of the SQLite file |
| `VERIBORDER_MAX_UPLOAD_MB` | `16` | Upload limit for all images of one screening together |

## Privacy

- Uploads stay in RAM. Flask's habit of writing larger uploads to a temporary file is switched off, and
  images go to Tesseract through a pipe instead of a file.
- Document numbers are masked in every answer, on the page, in the PDF and in the audit log. The PDF also
  leaves out the name and birth date.
- The heatmap shows block averages, so printed text cannot be read from it.
- The watchlist file holds the numbers you add. Use invented ones.

## What it cannot do

- **REAL is not proof.** A forger who recalculates the check digits and prints a clean copy passes these
  checks. Holograms, UV ink and chips cannot be checked from a photo.
- **ELA misses some edits.** It works when the edited file was last saved at a different quality than the
  original. It is blind when that last save was also near Q = 90, when the original was of very high
  quality, or when the picture went through a messaging app afterwards.
- **General IDs carry no check digits**, so only format, dates, pixels and the watchlist speak for them.
- **Two frames stop simple tricks only**, such as a printed photo. A replayed video can pass. The limits
  were set with simulated frames, not with many real people.
- All thresholds were tuned on synthetic documents and a small set of photos. Do not use this app to
  decide about real people.

## Licences

The faces are computer-generated and licensed for **non-commercial use only**
(`portraits/ATTRIBUTION.md`). Models: `models/README.md`. Fonts: `fonts/LICENSES.md`.
