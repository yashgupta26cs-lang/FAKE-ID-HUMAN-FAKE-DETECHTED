"""Stage 5: turn the stage results into one Trust Score from 0 to 100 and a verdict.

The score is built in two steps:

1. A weighted average. Every stage that ran contributes its weight times its own score. Skipped
   stages are left out and the other weights grow to fill 100, so a missing selfie costs nothing.

2. Limits. An average alone would be dangerous: four good stages would outvote one proven forgery
   (a passport with a broken check digit would still reach about 65). So each kind of evidence
   sets a ceiling that the score cannot exceed.

Two rules protect honest people. FAKE needs positive evidence of fraud: without it the score never
falls below 50. And anything unclear stays below 75, so an unreadable document never passes.
"""

from . import FAIL, PASS, detail, finding, module_result, skipped

REAL, CHECK_AGAIN, FAKE = "REAL", "CHECK AGAIN", "FAKE"
PASS_FROM, REVIEW_FROM = 75, 50

WEIGHTS = {"quality": 10, "ocr_mrz": 35, "ela_exif": 25, "face": 15, "watchlist": 15}

# Ceilings below 50 are for evidence of fraud, the others for things a person must look at.
CEILINGS = {
    "WATCHLIST_HIT": 15,
    "MRZ_CHECK_FAILED": 30,
    "ELA_TAMPER": 35,
    "FACE_MISMATCH": 35,
    "IMPOSSIBLE_DATES": 40,
    "QUALITY_RETAKE": 60,
    "MRZ_UNREADABLE": 60,
    "MRZ_AMBIGUOUS": 60,
    "PRINT_MISMATCH": 60,
    "FIELDS_MISSING": 60,
    "DATES_UNCLEAR": 60,
    "EXPIRED": 60,
    "EDITOR_SIGNATURE": 60,
    "LIVENESS_NOT_SHOWN": 60,
    "FACE_UNCLEAR": 65,
    "FACE_UNCERTAIN": 65,
    "ELA_SUSPICIOUS": 70,
}


def watchlist_module(number, entry):
    """Describe the outcome of the watchlist lookup done in db.py."""
    title = "Watchlist"
    if not number:
        return skipped("watchlist", title, "No document number was read, so there was nothing to look up.")
    if entry:
        return module_result("watchlist", title, FAIL, 0.0, "This document number is on the watchlist.",
                             [detail("Listed as", entry["reason"], FAIL)],
                             [finding("WATCHLIST_HIT", "The document number is on the watchlist: %s."
                                      % entry["reason"])])
    return module_result("watchlist", title, PASS, 1.0, "The document number is not on the watchlist.",
                         [detail("Lookup", "No match")])


def compute_verdict(modules):
    """Add weight and contribution to every module and return the overall result."""
    active = [m for m in modules if m["score"] is not None]
    total_weight = sum(WEIGHTS[m["key"]] for m in active)
    average = 0.0
    for module in modules:
        share = 100.0 * WEIGHTS[module["key"]] / total_weight if module["score"] is not None else 0.0
        module["max_points"] = round(share, 1)
        module["points"] = round(share * (module["score"] or 0.0), 1)
        average += share * (module["score"] or 0.0)

    findings = [f for m in modules for f in m["findings"]]
    findings.sort(key=lambda f: CEILINGS[f["code"]])
    fraud = [f for f in findings if CEILINGS[f["code"]] < REVIEW_FROM]
    score = average
    if findings:
        score = min(score, CEILINGS[findings[0]["code"]])
    if fraud:
        score -= 5 * (len(fraud) - 1)               # every further proof lowers the score a little
    else:
        score = max(score, REVIEW_FROM)
    score = int(round(max(0.0, min(100.0, score))))

    if score >= PASS_FROM:
        verdict, headline = REAL, "No sign of forgery was found in the checks that ran."
    elif score >= REVIEW_FROM:
        retake = any(f["code"] == "QUALITY_RETAKE" for f in findings)
        verdict = CHECK_AGAIN
        headline = ("The photo is too unclear. Please take it again." if retake
                    else "Something here needs a person's attention before this can pass.")
    else:
        verdict, headline = FAKE, "Evidence of fraud was found. Send this document to manual inspection."

    average = int(round(average))
    if not findings:
        note = "Weighted average of all checks that ran."
    elif score < average:
        note = "The weighted average is %d. It was limited because: %s" % (average, findings[0]["message"])
    elif score > average:
        note = ("The weighted average is %d. It was raised to %d because nothing here proves fraud."
                % (average, score))
    else:
        note = "Weighted average of all checks that ran."
    return {"verdict": verdict, "trust_score": score, "weighted_average": average, "headline": headline,
            "score_note": note, "reasons": [f["message"] for f in findings]}
