"""Stage 4: is the person in front of the camera the person on the document, and are they real?"""

import os
import threading

import cv2
import numpy as np

from . import FAIL, PASS, REVIEW, detail, finding, module_result, skipped

TITLE = "Face and liveness"
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DETECTOR_FILE = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
EMBEDDER_FILE = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")

DIFFERENT_PERSON = 0.363    # the limit published for SFace: below it, two different people
SAME_PERSON = 0.45          # a little stricter, because ID portraits are small and old
STILL = 0.006               # movement below 0.6 % of the eye distance: nothing moved at all
RIGID = 0.024               # uneven movement below 2.4 %: moved like a flat picture
SIDE = 160                  # working size of the face crop for the motion check

_models = None
_models_lock = threading.Lock()


def load_models():
    """Load both networks once and keep them. Returns None when the files are missing."""
    global _models
    with _models_lock:
        if _models is None and os.path.exists(DETECTOR_FILE) and os.path.exists(EMBEDDER_FILE):
            detector = cv2.FaceDetectorYN.create(DETECTOR_FILE, "", (320, 320), score_threshold=0.7)
            _models = (detector, cv2.FaceRecognizerSF.create(EMBEDDER_FILE, ""))
    return _models


def find_face(bgr):
    """The largest face as 15 numbers: box, five landmarks (eyes, nose, mouth corners), confidence."""
    detector = load_models()[0]
    scale = min(1.0, 640.0 / max(bgr.shape[:2]))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    detector.setInputSize((small.shape[1], small.shape[0]))
    faces = detector.detect(small)[1]
    if faces is None:
        return None
    # Documents may repeat the portrait as a small ghost image, so take the largest one.
    face = max(faces, key=lambda f: f[2] * f[3]).copy()
    face[:14] /= scale
    return face


def describe_face(bgr, face):
    """Turn a face into 128 numbers (an "embedding").

    alignCrop() first rotates and scales the face so that eyes, nose and mouth land on fixed
    positions. The network then places photos of the same person close together.
    """
    embedder = load_models()[1]
    return embedder.feature(embedder.alignCrop(bgr, face)).ravel().astype(np.float32)


def cosine_similarity(a, b):
    """1.0 = same direction, 0 = unrelated.

    WHY COSINE: each embedding is an arrow in 128-dimensional space. Identity is in the arrow's
    direction, while its length depends on things like contrast. Dividing the dot product by both
    lengths leaves only the cosine of the angle between the arrows, so a dim selfie and a bright
    ID portrait of one person still match.
    """
    lengths = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b)) / lengths if lengths else 0.0


def measure_motion(frame1, face1, frame2, face2):
    """Compare two frames taken about 0.8 s apart. Returns (total movement, uneven movement).

    Both are fractions of the distance between the eyes, so the camera distance cancels out.

    WHY IT WORKS: when a printed photo or a phone screen moves, all its points move together, like
    a sheet of paper. One 3 x 3 matrix (a homography: shift, turn, scale and tilt of a flat thing)
    describes that completely. A real head has depth: when it turns, the nose travels further than
    the ears, and eyelids and lips move on their own. So we find the flat-sheet movement that
    explains the second frame best, undo it, and measure what still does not fit.
    """
    eyes = float(np.linalg.norm(face1[4:6] - face1[6:8])) or 1.0
    x, y, w, h = face1[:4]
    # Cut out the same enlarged face region from both frames, SIDE pixels wide.
    side = 1.3 * max(w, h)
    left, top = x + w / 2 - side / 2, y + h / 2 - side / 2
    zoom = SIDE / side
    unit = eyes * zoom
    matrix = np.float32([[zoom, 0, -left * zoom], [0, zoom, -top * zoom]])
    # Blurring calms the sensor noise.
    first, second = [cv2.GaussianBlur(cv2.warpAffine(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), matrix, (SIDE, SIDE),
                                                     flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE), (5, 5), 0)
                     for f in (frame1, frame2)]
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    middle = SIDE / 2.0
    inside = ((xx - middle) / (0.40 * w * zoom)) ** 2 + ((yy - middle) / (0.44 * h * zoom)) ** 2 < 1

    # The five landmarks give a first guess, then ECC refines it by comparing the pixels directly.
    points1, points2 = [(f[4:14].reshape(5, 2) - (left, top)) * zoom for f in (face1, face2)]
    guess = cv2.estimateAffinePartial2D(points1.astype(np.float32), points2.astype(np.float32))[0]
    sheet = np.eye(3, dtype=np.float32)
    if guess is not None:
        sheet[:2] = guess
    try:
        sheet = cv2.findTransformECC(first, second, sheet, cv2.MOTION_HOMOGRAPHY,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
                                     inside.astype(np.uint8), 5)[1]
    except cv2.error:
        pass                    # no better fit was found: keep the landmark guess
    grid = np.column_stack([xx[inside], yy[inside], np.ones(int(inside.sum()), np.float32)])
    target = grid @ sheet.T
    total = np.linalg.norm(target[:, :2] / target[:, 2:] - grid[:, :2], axis=1).mean() / unit

    flattened = cv2.warpPerspective(second, sheet, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
    # Optical flow: how far is every pixel still away from its place in the first frame?
    flow = cv2.calcOpticalFlowFarneback(first, flattened, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    uneven = np.percentile(np.linalg.norm(flow[inside], axis=1), 95) / unit
    return float(total), float(uneven)


def screen_face(document, frames):
    """`document` is the straightened ID image, `frames` holds 0, 1 or 2 images of the live person."""
    if not frames:
        return skipped("face", TITLE, "No selfie was given, so only the document was checked. "
                                      "This does not lower the score.")
    if load_models() is None:
        return skipped("face", TITLE, "The face models are not installed on this server.")

    def unclear(message, rows):
        return module_result("face", TITLE, REVIEW, 0.4, message, rows, [finding("FACE_UNCLEAR", message)])

    on_document = find_face(document)
    if on_document is None:
        return unclear("No face was found on the document, so it cannot be compared with the selfie.",
                       [detail("Portrait on the document", "Not found", REVIEW)])
    rows = [detail("Portrait on the document", "Found")]
    faces = [find_face(frame) for frame in frames]
    if any(face is None for face in faces):
        rows.append(detail("Face in the selfie", "Not found", REVIEW))
        return unclear("No face was found in the selfie. Look straight at the camera in good light.", rows)

    portrait = describe_face(document, on_document)
    live = [describe_face(frame, face) for frame, face in zip(frames, faces)]
    # With two frames the lower similarity counts, so nobody can swap places between them.
    similarity = min(cosine_similarity(portrait, one) for one in live)
    findings = []
    text = "%.2f, same person from %.2f" % (similarity, SAME_PERSON)
    if similarity >= SAME_PERSON:
        rows.append(detail("Similarity (cosine)", text))
    elif similarity >= DIFFERENT_PERSON:
        rows.append(detail("Similarity (cosine)", text, REVIEW))
        findings.append(finding("FACE_UNCERTAIN", "The two faces are similar, but not clearly the same person."))
    else:
        rows.append(detail("Similarity (cosine)", text, FAIL))
        findings.append(finding("FACE_MISMATCH", "The person in the selfie is not the person on the document."))

    if len(frames) == 2:
        # Sensor noise differs in every real capture, so two identical frames are one copied file.
        identical = frames[0].shape == frames[1].shape and not cv2.absdiff(frames[0], frames[1]).any()
        total, uneven = measure_motion(frames[0], faces[0], frames[1], faces[1])
        shown = "movement %.1f%%, of which uneven %.1f%% of the eye distance" % (total * 100, uneven * 100)
        if identical or max(total, uneven) < STILL:
            rows.append(detail("Liveness", "No movement between the frames: " + shown, REVIEW))
            findings.append(finding("LIVENESS_NOT_SHOWN", "Nothing moved between the two frames, as with a printed "
                                                          "photo. Capture again and turn your head slightly."))
        elif uneven < RIGID:
            rows.append(detail("Liveness", "Moved like a flat picture: " + shown, REVIEW))
            findings.append(finding("LIVENESS_NOT_SHOWN", "The face moved like a flat picture, as when a photo or "
                                                          "phone screen is held up. Capture again and turn your head "
                                                          "slightly."))
        else:
            rows.append(detail("Liveness", "Natural movement: " + shown))
    else:
        rows.append(detail("Liveness", "Not tested. A single photo cannot show it, use the webcam for that"))

    codes = {f["code"] for f in findings}
    if "FACE_MISMATCH" in codes:
        return module_result("face", TITLE, FAIL, 0.0, findings[0]["message"], rows, findings)
    if codes:
        return module_result("face", TITLE, REVIEW, 0.4, findings[0]["message"], rows, findings)
    return module_result("face", TITLE, PASS, 1.0, "The person in the selfie matches the portrait on the document.",
                         rows)
