"""Run with:  python -m unittest -v        (inside the project folder)

Uses a temporary database, so your own watchlist is not touched.
"""

import io
import json
import os
import sys
import tempfile
import unittest
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_folder = tempfile.TemporaryDirectory()
os.environ["VERIBORDER_DB"] = os.path.join(_folder.name, "test.db")
os.environ.pop("VERIBORDER_ADMIN_KEY", None)

import cv2                                          # noqa: E402
import numpy as np                                  # noqa: E402
from PIL import Image, ImageDraw                    # noqa: E402

import app as server                                # noqa: E402
import generate_specimens as specimens              # noqa: E402
from forensics import ocr_mrz, quality, scoring     # noqa: E402

FULL_NUMBERS = ("UT5534821", "UK7710362", "UM3390475", "UH9126540", "UA2045718", "UX8800417",
                "0045127", "ACU-2025-08163")


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class Api(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()

    def screen(self, document, mode="passport", selfies=()):
        data = {"mode": mode, "document": (io.BytesIO(document), "d")}
        for key, selfie in zip(("selfie", "selfie2"), selfies):
            data[key] = (io.BytesIO(selfie), "s")
        return self.client.post("/api/screen", data=data)

    @staticmethod
    def module(result, key):
        return next(m for m in result["modules"] if m["key"] == key)


class Specimens(Api):
    def test_every_specimen_gets_its_verdict_and_hides_its_number(self):
        cases = self.client.get("/api/specimens").json["specimens"]
        self.assertEqual(len(cases), 12)
        for case in cases:
            with self.subTest(case["id"], title=case["title"]):
                images = [self.client.get(url, buffered=True).data for url in [case["document_url"], *case["selfie_urls"]]]
                response = self.screen(images[0], case["mode"], images[1:])
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["verdict"], case["expected"])
                for number in FULL_NUMBERS:
                    self.assertNotIn(number, response.text)

    def test_document_only_scan_is_not_penalised(self):
        document = specimens.jpeg(specimens.scan(specimens.draw_passport(specimens.OSKAR), 2))
        result = self.screen(document).json
        self.assertEqual(self.module(result, "face")["status"], "SKIPPED")
        self.assertEqual(result["trust_score"], 100)


class HardCases(Api):
    def passport(self):
        return specimens.scan(specimens.draw_passport(specimens.MIRA), 1)

    def test_glare_asks_for_a_retake(self):
        page = self.passport()
        ImageDraw.Draw(page).ellipse([350, 200, 700, 480], fill=(255, 255, 255))
        result = self.screen(specimens.jpeg(page)).json
        self.assertEqual(result["verdict"], "CHECK AGAIN")
        self.assertIn("flash", " ".join(result["advice"]))

    def test_picture_without_a_document_never_passes(self):
        noise = np.random.default_rng(1).integers(0, 255, (700, 1000, 3), np.uint8)
        for mode in ("passport", "general"):
            self.assertEqual(self.screen(png(Image.fromarray(noise)), mode).json["verdict"], "CHECK AGAIN")

    def test_impossible_dates_on_a_card(self):
        card = dict(specimens.LICENCE, rows=[
            ("Name", "RUBEN CASTELL"), ("Licence No.", "UT07 2019 0045127"), ("Date of birth", "09 AUG 1994"),
            ("Date of issue", "02 MAY 2034"), ("Valid until", "01 MAY 2033")])
        result = self.screen(specimens.jpeg(specimens.scan(specimens.draw_card(card), 3)), "general").json
        self.assertEqual(result["verdict"], "FAKE")
        self.assertEqual(self.module(result, "ocr_mrz")["status"], "FAIL")

    def test_still_or_flat_picture_fails_liveness(self):
        document = specimens.jpeg(self.passport())
        still = [specimens.selfie("a", 1), specimens.selfie("a", 2)]
        frame = np.asarray(Image.open(io.BytesIO(still[0])))
        corners = np.float32([[0, 0], [640, 0], [640, 640], [0, 640]])
        moved = np.float32([[20, 10], [625, -5], [640, 650], [-10, 635]])
        tilted = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(corners, moved), (640, 640), borderMode=1)
        for frames in (still, [still[0], still[0]], [still[0], specimens.jpeg(Image.fromarray(tilted))]):
            result = self.screen(document, selfies=frames).json
            self.assertEqual(result["verdict"], "CHECK AGAIN")
            self.assertIn("LIVENESS_NOT_SHOWN", [f["code"] for f in self.module(result, "face")["findings"]])
        live = [still[0], specimens.selfie("a", 2, 1, turn=14)]
        self.assertEqual(self.screen(document, selfies=live).json["verdict"], "REAL")

    def test_unreadable_uploads_get_a_clear_error(self):
        self.assertEqual(self.client.post("/api/screen", data={"mode": "passport"}).status_code, 400)
        self.assertEqual(self.screen(b"x", "visa").status_code, 400)
        for data in (b"", b"not an image", specimens.jpeg(self.passport())[:3000]):
            response = self.screen(data)
            self.assertEqual(response.status_code, 422)
            self.assertTrue(response.json["error"])

    def test_huge_png_is_refused_before_unpacking(self):
        self.assertEqual(self.screen(png(Image.new("1", (9000, 9000)))).status_code, 422)


class Report(Api):
    def test_report_accepts_only_unchanged_results(self):
        result = self.screen(specimens.jpeg(specimens.scan(specimens.draw_passport(specimens.THEO), 10))).json
        # A browser drops the ".0" from whole numbers. The signature must survive that.
        copy = json.loads(json.dumps(result).replace(".0,", ",").replace(".0}", "}"))
        response = self.client.post("/api/report", json=copy)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data.startswith(b"%PDF"))
        copy["verdict"], copy["trust_score"] = "REAL", 99
        self.assertEqual(self.client.post("/api/report", json=copy).status_code, 409)
        self.assertEqual(self.client.post("/api/report", json={"verdict": "REAL"}).status_code, 400)


class Watchlist(Api):
    def test_add_screen_and_remove(self):
        added = self.client.post("/api/watchlist", json={"number": "UT 5534821", "reason": "Test"})
        self.assertEqual(added.status_code, 201)
        self.assertNotIn("5534821", self.client.get("/api/watchlist").text)
        document = specimens.jpeg(specimens.scan(specimens.draw_passport(specimens.MIRA), 1))
        self.assertEqual(self.screen(document).json["verdict"], "FAKE")
        self.assertEqual(self.client.post("/api/watchlist", json={"number": "UT5534821"}).status_code, 400)
        self.assertEqual(self.client.delete("/api/watchlist", json={"id": added.json["id"]}).status_code, 200)
        self.assertEqual(self.client.delete("/api/watchlist", json={"number": "UT5534821"}).status_code, 404)
        self.assertEqual(self.screen(document).json["verdict"], "REAL")

    def test_admin_key(self):
        server.ADMIN_KEY = "schlüssel"
        try:
            body = {"number": "UT9999999"}
            self.assertEqual(self.client.post("/api/watchlist", json=body).status_code, 403)
            key = {"X-Admin-Key": "schl%C3%BCssel"}
            self.assertEqual(self.client.post("/api/watchlist", json=body, headers=key).status_code, 201)
            self.assertEqual(self.client.delete("/api/watchlist", json=body, headers=key).status_code, 200)
        finally:
            server.ADMIN_KEY = ""


class Mathematics(unittest.TestCase):
    def test_check_digits_of_the_icao_example_passport(self):
        # The sample line printed in ICAO Doc 9303 part 4.
        line2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
        self.assertTrue(all(row["ok"] for row in ocr_mrz.check_line2(line2)))

    def test_every_single_digit_change_is_caught(self):
        for position in range(6):
            for digit in "0123456789":
                changed = "740812"[:position] + digit + "740812"[position + 1:]
                self.assertEqual(ocr_mrz.icao_check_digit(changed) == "2", changed == "740812")

    def test_dates(self):
        self.assertEqual(ocr_mrz.find_dates("31 FEB 2020 / 5.3.2021 / 2024-12-01 / 07 May 1999"),
                         [date(2021, 3, 5), date(2024, 12, 1), date(1999, 5, 7)])
        self.assertEqual(ocr_mrz.mrz_date("740812", True, date(2026, 1, 1)), date(1974, 8, 12))

    def test_masking(self):
        self.assertEqual(ocr_mrz.mask_number("1234 5678 4821"), "XXXX-XXXX-4821")
        self.assertEqual(ocr_mrz.mask_number("AB123"), "XXXX-XXXX-23")
        self.assertEqual(ocr_mrz.mask_number("AB1"), "XXXX-XXXX-XXXX")

    def test_common_id_layouts(self):
        def fields(*lines):
            words = []
            for row, line in enumerate(lines):
                x, found = 10, []
                for word in line.split():
                    found.append((word.upper(), x, row * 40, x + 12 * len(word), row * 40 + 20))
                    x += 12 * len(word) + 10
                words.append(found)
            return ocr_mrz.extract_fields(words)
        found = fields("Name: Asha Rao", "DOB: 05/03/2001", "USN: 1RN25CS042", "Valid upto 30-06-2029")
        self.assertEqual(found, {"name": "ASHA RAO", "dob": date(2001, 3, 5), "number": "1RN25CS042",
                                 "expiry": date(2029, 6, 30)})

    def test_blur_lowers_the_laplacian_variance(self):
        page = np.asarray(specimens.draw_card(specimens.LICENCE).convert("L"))
        self.assertGreater(quality.laplacian_variance(page),
                           10 * quality.laplacian_variance(cv2.GaussianBlur(page, (0, 0), 3)))

    def test_every_finding_code_has_a_ceiling(self):
        import re
        folder = os.path.join(ROOT, "forensics")
        for name in os.listdir(folder):
            if name.endswith(".py"):
                with open(os.path.join(folder, name), encoding="utf-8") as handle:
                    for code in re.findall(r'"([A-Z]+_[A-Z_]+|EXPIRED)"', handle.read()):
                        if code not in ("PASS", "TIFF_DEFLATE"):
                            self.assertIn(code, scoring.CEILINGS, name)


if __name__ == "__main__":
    unittest.main()
