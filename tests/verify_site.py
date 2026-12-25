"""
VeriBorder AI - page address, search and app-install checks
===========================================================

    python tests/verify_site.py

Runs in-process with a temporary database. Needs sample_docs/ for the history check. Exit code 0
when every check passes.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")


def visible(html: str) -> str:
    """Page text without the parts a visitor (or search engine) does not see."""
    html = re.sub(r"<template.*?</template>|<script.*?</script>", "", html, flags=re.S)
    return re.sub(r'<div class="view"[^>]* hidden>.*?(?=<template|<footer|<div class="view")', "", html, flags=re.S)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="veriborder-site-") as tmp:
        os.environ.update(VERIBORDER_DB=os.path.join(tmp, "t.db"), VERIBORDER_UPLOADS=os.path.join(tmp, "uploads"),
                          VERIBORDER_SITE_URL="https://example.test/", VERIBORDER_GOOGLE_VERIFICATION='abc"123')
        from fastapi.testclient import TestClient

        import app as veriborder_app

        with TestClient(veriborder_app.app) as client:
            print("1. Search engines")
            urls = [e.text for e in ET.fromstring(client.get("/sitemap.xml").content).iter() if e.tag.endswith("}loc")]
            check("sitemap lists the 7 pages", len(urls) == 7, ", ".join(u.replace("https://example.test", "") for u in urls))
            check("robots.txt points to the sitemap", "https://example.test/sitemap.xml" in client.get("/robots.txt").text)
            titles, headings = set(), set()
            for url in urls:
                path = url.replace("https://example.test", "")
                res = client.get(path)
                html = res.text
                heads = re.findall(r"<h1[^>]*>(.+?)</h1>", visible(html), re.S)
                titles.add(re.search(r"<title>(.*?)</title>", html)[1])
                headings.update(heads)
                check(f"{path} has one heading and its own address", res.status_code == 200 and len(heads) == 1
                      and f'<link rel="canonical" href="{url}">' in html and client.head(path).status_code == 200)
            check("every title and heading is different", len(titles) == len(headings) == len(urls))
            home = client.get("/").text
            data = json.loads(re.search(r'ld\+json">(.*?)</script>', home, re.S)[1])
            check("site name data is valid JSON", data[0]["name"] == "VeriBorder")
            check("Google code is escaped", 'content="abc&quot;123"' in home)

            print("2. Install as an app")
            manifest = client.get("/manifest.webmanifest").json()
            files = [i["src"] for i in manifest["icons"] + manifest["screenshots"]] + ["/favicon.ico", "/static/icons/share.png"]
            missing = [f for f in files if client.get(f).status_code != 200]
            check("manifest icons exist", not missing, ", ".join(missing))
            worker = client.get("/sw.js").text
            saved = json.loads(re.search(r"const PAGES = (\[.*?\]);", worker)[1])
            assets = json.loads(re.search(r"const ASSETS = (\[.*?\]);", worker, re.S)[1].replace("OFFLINE", '"/static/offline.html"'))
            check("every file the app saves exists", all(client.get(p).status_code == 200 for p in saved + assets))
            check("nothing private is saved", not any(p.startswith(("/api", "/uploads", "/samples")) for p in saved + assets))

            print("3. Audit History is safe to show to strangers")
            case = client.get("/api/samples").json()["cases"][0]
            files = {k: ("x.jpg", open(os.path.join(ROOT, "sample_docs", case[f]), "rb"), "image/jpeg")
                     for k, f in (("document_image", "document"), ("live_selfie", "selfie"))}
            scan = client.post("/api/screen", files=files, data={"privacy_mode": "false"}).json()
            shown = client.get("/api/logs").text
            person = scan["document"]
            check("the scan itself was read", bool(person["full_name"] and person["doc_number"]))
            check("no name, ID number, birth date or full scan id", not any(
                str(v) in shown for v in (person["full_name"], person["doc_number"], person["dob"], scan["scan_id"])))
            check("the person who scanned can still get the PDF",
                  client.get(f"/api/report/{scan['scan_id']}").status_code == 200)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
