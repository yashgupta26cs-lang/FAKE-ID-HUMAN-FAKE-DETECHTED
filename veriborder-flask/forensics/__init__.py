"""The screening stages of VeriBorder AI, one module per stage.

Every stage returns the same kind of dictionary (built by `module_result` below), so the
scoring engine, the web page and the PDF report can treat all stages alike.
"""

PASS = "PASS"          # the stage found nothing wrong
REVIEW = "REVIEW"      # a person should look, or the photo should be retaken
FAIL = "FAIL"          # the stage found positive evidence of fraud
SKIPPED = "SKIPPED"    # the stage did not run (for example, no selfie was given)


def finding(code, message):
    """One thing a stage noticed. `code` is looked up in scoring.py, `message` is for people."""
    return {"code": code, "message": message}


def detail(label, value, status=PASS, private=False):
    """One row in a module card. `private` rows (birth dates) are left out of the PDF report."""
    return {"label": label, "value": str(value), "status": status, "private": private}


def module_result(key, title, status, score, summary, details=None, findings=None):
    """`score` runs from 0.0 (bad) to 1.0 (good). A skipped stage has the score None."""
    return {
        "key": key,
        "title": title,
        "status": status,
        "score": None if score is None else round(float(score), 3),
        "summary": summary,
        "details": details or [],
        "findings": findings or [],
    }


def skipped(key, title, reason):
    return module_result(key, title, SKIPPED, None, reason)
