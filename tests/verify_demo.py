"""
VeriBorder AI - Demo Day verification script
============================================

Checks, end to end through the HTTP API:
  1. GET  /api/health returns {"status": "ok"}
  2. all 15 specimen cases (5 genuine, 10 threats) through POST /api/screen give the
     expected REAL / FAKE verdict, and how long each one takes
  3. a synthetic General Photo ID with no MRZ (phone photo of a college-style card) plus a
     matching selfie, with privacy_mode=true: REAL verdict, ID number masked, and nothing
     personal written to SQLite or to the uploads folder
  4. watchlist add (POST) and delete (DELETE), checked with GET

Usage
-----
    python tests/verify_demo.py                       # in-process server, temporary DB + uploads
    python tests/verify_demo.py --base-url https://veriborder-ai.onrender.com --max-seconds 8

In-process mode needs sample_docs/ (run `python generate_samples.py` first) and Tesseract.
Exit code 0 when every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

VERDICT = {"CLEAR": "REAL", "REJECT": "FAKE", "FLAG": "CHECK AGAIN"}
results = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    return ok


class Remote:
    """Tiny HTTP client with the same surface as FastAPI's TestClient (stdlib only)."""

    def __init__(self, base: str) -> None:
        import urllib.request

        self.base = base.rstrip("/")
        self._req = urllib.request

    def _send(self, method, path, data=None, headers=None):
        req = self._req.Request(self.base + path, data=data, method=method, headers=headers or {})
        try:
            with self._req.urlopen(req, timeout=120) as r:
                return _Resp(r.status, r.read())
        except Exception as exc:  # noqa: BLE001 - HTTPError carries a status + body
            if hasattr(exc, "code"):
                return _Resp(exc.code, exc.read())
            raise

    def get(self, path):
        return self._send("GET", path)

    def delete(self, path):
        return self._send("DELETE", path)

    def post(self, path, json=None, files=None, data=None):
        import json as _json
        import uuid

        if json is not None:
            return self._send("POST", path, _json.dumps(json).encode(), {"Content-Type": "application/json"})
        boundary = uuid.uuid4().hex
        body = b""
        for k, v in (data or {}).items():
            body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").encode()
        for k, (fname, content, ctype) in (files or {}).items():
            body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
                     f"Content-Type: {ctype}\r\n\r\n").encode() + content + b"\r\n"
        body += f"--{boundary}--\r\n".encode()
        return self._send("POST", path, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})


class _Resp:
    def __init__(self, status, body):
        self.status_code, self.content = status, body

    def json(self):
        return json.loads(self.content.decode() or "null")


def screen(client, doc: bytes, selfie: bytes, mode="passport", privacy=True):
    t = time.perf_counter()
    r = client.post("/api/screen",
                    files={"document_image": ("document.jpg", doc, "image/jpeg"),
                           "live_selfie": ("selfie.jpg", selfie, "image/jpeg")},
                    data={"doc_mode": mode, "privacy_mode": "true" if privacy else "false"})
    return r, time.perf_counter() - t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", help="test a running server instead of an in-process one")
    ap.add_argument("--max-seconds", type=float, default=2.5,
                    help="per-scan time limit (default 2.5 s; the target is about 1.5-2 s)")
    args = ap.parse_args()

    tmp = None
    db_path = upload_dir = None
    if args.base_url:
        client = Remote(args.base_url)
        fetch = lambda p: client.get(p).content  # noqa: E731
    else:
        tmp = tempfile.mkdtemp(prefix="veriborder-test-")
        db_path = os.path.join(tmp, "test.db")
        upload_dir = os.path.join(tmp, "uploads")
        os.environ["VERIBORDER_DB"] = db_path
        os.environ["VERIBORDER_UPLOADS"] = upload_dir
        from fastapi.testclient import TestClient

        import app as veriborder_app

        client = TestClient(veriborder_app.app)
        client.__enter__()
        fetch = lambda p: open(os.path.join(ROOT, "sample_docs", os.path.basename(p)), "rb").read()  # noqa: E731

    try:
        print("1. Health")
        r = client.get("/api/health")
        check("GET /api/health", r.status_code == 200 and r.json() == {"status": "ok"}, str(r.json()))

        print("2. All specimen cases (Privacy Shield on, as in the UI)")
        cases = client.get("/api/samples").json()["cases"]
        times = []
        for c in cases:          # generator order: #01 is screened before #12 (duplicate identity)
            r, dt = screen(client, fetch(c["document_url"]), fetch(c["selfie_url"]), mode=c.get("doc_mode", "passport"))
            j = r.json() if r.status_code == 200 else {}
            got = VERDICT.get(j.get("verdict_code"), f"HTTP {r.status_code}")
            times.append(dt)
            check(f"{c['document']:<38} expect {c['expected']:<4}", got == c["expected"] and dt <= args.max_seconds,
                  f"got {got} in {dt:.2f} s (server {j.get('processing_time_ms', 0) / 1000:.2f} s)")
        if times:
            print(f"     average {sum(times) / len(times):.2f} s, slowest {max(times):.2f} s")

        print("3. General Photo ID (no MRZ) + matching selfie, privacy_mode=true")
        from tests import general_id_specimen as gid

        doc, selfie = gid.build()
        raw_id = gid.CARD["id"]
        r, dt = screen(client, doc, selfie, mode="general", privacy=True)
        j = r.json()
        verdict = VERDICT.get(j.get("verdict_code"))
        number = (j.get("document") or {}).get("doc_number") or ""
        check("verdict REAL", verdict == "REAL", f"{j.get('verdict')} ({j.get('trust_score')}/100) in {dt:.2f} s")
        check("fields read", bool((j.get("document") or {}).get("full_name") and (j.get("document") or {}).get("dob")),
              f"name={j['document'].get('full_name')}, dob={j['document'].get('dob')}, "
              f"valid thru={j['document'].get('expiry_date')}")
        check("ID number masked in the response", number.startswith("X") and number.endswith(raw_id[-4:])
              and raw_id not in json.dumps(j), number)
        check("no file URLs, inline proof images only",
              not any((j.get("media") or {}).values()) and all((j.get("proof") or {}).get(k)
                                                               for k in ("document", "ela", "document_face", "selfie_face")))
        if db_path:
            rolled = []
            original = tempfile.SpooledTemporaryFile.rollover
            tempfile.SpooledTemporaryFile.rollover = lambda f: (rolled.append(1), original(f))[1]
            try:      # padding after the JPEG end marker makes a 5 MB upload, like a phone photo
                r, _ = screen(client, doc + bytes(5 * 1024 * 1024), selfie, mode="general", privacy=True)
            finally:
                tempfile.SpooledTemporaryFile.rollover = original
            check("5 MB upload never touches the disk", r.status_code == 200 and not rolled,
                  f"HTTP {r.status_code}, {len(rolled)} temporary files")
            con = sqlite3.connect(db_path)
            row = con.execute("SELECT doc_number, holder_name, nationality, dob, expiry_date, face_signature_json, "
                              "flags_json FROM scan_history WHERE scan_id = ?", (j["scan_id"],)).fetchone()
            dump = "\n".join(str(r) for r in con.execute("SELECT * FROM scan_history").fetchall())
            con.close()
            check("SQLite row is an anonymous audit counter",
                  row is not None and all(v is None for v in row[:6]), str(row[:6]) if row else "no row")
            check("no raw ID number or name anywhere in SQLite",
                  raw_id not in dump and gid.CARD["name"].split()[-1] not in dump)
            stored = [f for f in os.listdir(upload_dir) if f.startswith(j["scan_id"])] if os.path.isdir(upload_dir) else []
            check("no images written to disk", not stored, ", ".join(stored))
        else:
            logs = client.get("/api/logs?limit=50").json()["scans"]
            row = next((s for s in logs if s["scan_id"][:-8] == j["scan_id"][:-8]), None)
            check("history row has no personal data",
                  row is not None and not any(row.get(k) for k in ("doc_number", "holder_name", "dob", "expiry_date")))

        print("4. Watchlist add and delete")
        doc_no = "TEST4821X"
        r = client.post("/api/watchlist", json={"doc_number": doc_no, "reason": "Automated test entry",
                                                "alert_level": "ORANGE"})
        check("POST /api/watchlist", r.status_code == 201, str(r.json()))
        listed = [e["doc_number"] for e in client.get("/api/watchlist").json()["entries"]]
        check("GET /api/watchlist shows the entry", doc_no in listed)
        r = client.delete(f"/api/watchlist/{doc_no}")
        check("DELETE /api/watchlist/{doc}", r.status_code == 200, str(r.json()))
        listed = [e["doc_number"] for e in client.get("/api/watchlist").json()["entries"]]
        check("entry is gone", doc_no not in listed)
        check("deleting it again gives 404", client.delete(f"/api/watchlist/{doc_no}").status_code == 404)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)       # temporary DB + uploads

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
