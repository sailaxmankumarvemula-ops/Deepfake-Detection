# Assessment of the original project (v1) and how v2 addresses it

Every item below was verified against the v1 source. "Severity": **Critical** = the
system gives wrong answers or does not work; **High** = breaks in common situations or
is unsafe; **Medium** = quality / maintainability.

## A. Correctness of predictions

| # | Severity | Problem in v1 | v2 |
|---|----------|---------------|----|
| 1 | Critical | **Labels are very likely inverted.** `flow_from_directory` numbers classes alphabetically, so with folders `fake/` and `real/` the sigmoid output is P(**real**) (`fake`=0, `real`=1). Every prediction path treats a high output as "Fake". The class mapping is never saved, so it can't be checked later. | Class order is passed explicitly (`real`=0, `fake`=1), saved in `models/deepfake_model.json`, and applied by `fake_probability()`. Regression tests cover both orders. |
| 2 | Critical | **Colour channels are swapped at inference.** `detect.py` loads with `cv2.imread` (BGR), crops from that BGR array and feeds it to a model trained on RGB images. The webcam path also crops from the BGR `frame`. `detect.py` additionally passes BGR to MTCNN, which expects RGB (the webcam path converts for detection, the upload path does not). | Images are decoded with Pillow into RGB and stay RGB everywhere. |
| 3 | Critical | **Confidence is misleading / missing.** `confidence = prediction * 100` is shown for both labels, so a "Real" verdict displays the *fake* score. The result page never shows it at all (`result.html` prints only the label). | One unambiguous number, "fake probability", plus a three-way verdict (fake / real / inconclusive) and a score meter. |
| 4 | High | **Train/serve crop mismatch.** Training reads whole images from `data/train`; serving feeds tight MTCNN face boxes with no margin. Nothing guarantees the data looks like what the model sees in production. | `ml/prepare_data.py` builds the dataset with the *same* `crop_face()` (same margin and size) the web app uses; the margin is stored in the model metadata and used at serving time. |
| 5 | High | **Preprocessing lives outside the model, in two places.** VGG16 expects its own `preprocess_input`; the code divides by 255 instead, and `detect.py` / `realtime_detection.py` each re-implement it. | Preprocessing is inside the saved model graph; serving just supplies RGB pixels. |
| 6 | High | **Arbitrary, inconsistent thresholds.** 0.6 for uploads, 0.5 for webcam, neither calibrated. | Threshold is chosen on the validation set (Youden's J) and stored with the model; scores near it are reported as "inconclusive". |
| 7 | Medium | **Only the first face is reported** (`results[0]`), chosen arbitrarily; every face is scored with a separate `model.predict` call. | All faces are scored in one batch, largest first; the most suspicious face decides the overall verdict. |

## B. Training and evaluation

| # | Severity | Problem in v1 | v2 |
|---|----------|---------------|----|
| 8 | High | **Validation data is augmented.** The `validation_split` subset reuses the augmenting generator (rotation, shift, shear, zoom, flips), so validation numbers are noisy and pessimistic. | Augmentation is applied to training batches only. |
| 9 | High | **No held-out test set, no seed, accuracy only.** No AUC, precision/recall, confusion matrix or class weights; the 80/20 split is by file order; frames from the same video can land on both sides (leakage inflates validation accuracy). | Split per *source file*; train/val/test; AUC, balanced accuracy, precision, recall, F1 and a confusion matrix; class weights; fixed seed; `ml/evaluate.py`. |
| 10 | Medium | **Oversized head, no fine-tuning.** `Flatten` on 7x7x512 -> `Dense(512)` is about 12.8 M trainable parameters on a frozen VGG16. | Global-average-pooling head on EfficientNetB0 (or MobileNetV2 / Xception), two-phase training with a low-rate fine-tune and frozen BatchNorm. |
| 11 | Medium | **`train.py` is not a tool.** Runs at import, hard-coded paths/epochs, `models/` must already exist, saves legacy `.h5` only, no checkpoint of the best epoch, unused import. | CLI with arguments, best-checkpoint tracking across both phases, native `.keras` format, metadata sidecar, training history CSV. |

## C. Things that simply don't work

| # | Severity | Problem in v1 | v2 |
|---|----------|---------------|----|
| 12 | Critical | **The webcam button can't work.** `static/js/script.js` does `fetch('/webcam', {method: 'POST'})` but the route only accepts GET (-> 405), and the page expects JSON the server never returns. | Browser-side webcam (`getUserMedia`); frames are POSTed to `/api/detect`; boxes are drawn client-side. |
| 13 | Critical | **`GET /webcam` runs `cv2.imshow` on the *server*.** It blocks a worker until someone presses `q` on the server's keyboard, needs a display, only "works" when server and user share a machine, and any GET (prefetch, crawler) triggers the camera. | No server-side windows, no camera access on the server. |
| 14 | High | **First upload crashes.** `static/uploads/` is not in the repo, so `file.save()` raises `FileNotFoundError`. | Uploads are decoded in memory and never saved by the app (Flask may briefly buffer a large upload in a temporary file and deletes it automatically). |
| 15 | High | **App can't start without the model, and the model isn't in the repo.** `routes.py` calls `load_model()` at import time. There are also two Flask apps (`app/__init__.py` and `run.py`). | App factory; a missing or corrupt model puts the app in a clearly reported "unavailable" state (`/healthz` returns 503, the page explains why). |
| 16 | High | **Negative MTCNN coordinates are not clamped** in `detect.py`; negative slice indices wrap around or give an empty crop, and `cv2.resize` on an empty array raises -> 500. The webcam path clamps `x, y` but not `w, h`. | `FaceBox.clamped()` plus zero-padded square crops; unit-tested. |
| 17 | Medium | **EXIF rotation ignored, large images not downscaled.** Phone photos arrive sideways (no face found) and 12 MP images are slow. | EXIF transpose and a `MAX_IMAGE_SIDE` downscale. |
| 18 | Medium | **`MTCNN()` is constructed on every upload**, reloading its weights. | Detector is built once at start-up. |
| 19 | Medium | README says `python app.py`; the entry point is `run.py`. | README rewritten and verified against the code. |

## D. Security and privacy

| # | Severity | Problem in v1 | v2 |
|---|----------|---------------|----|
| 20 | High | `debug=True` (Werkzeug debugger allows code execution if the port is reachable) and a hard-coded `SECRET_KEY='supersecretkey'`. | Debug is off unless `FLASK_DEBUG=1`; no secret needed (no sessions). |
| 21 | High | **No upload validation.** Any file type, no size limit, user-chosen file names (collisions overwrite other users' files; `secure_filename` can reduce non-ASCII names to an empty string, which makes `file.save` target the folder itself). A non-image makes `cv2.imread` return `None` -> crash. | Size limit, format whitelist verified by content (not extension), decompression-bomb guard, in-memory decoding, JSON errors with proper status codes (400/413/415/503). |
| 22 | High | **Users' face photos are stored forever** under `static/uploads/` and served publicly. | Never saved by the app; responses carry `Cache-Control: no-store`. (Flask's temporary upload buffer, deleted automatically, is the only transient copy.) |
| 23 | Medium | `result.html` derives the image URL from an absolute file-system path via `split('static/')`; breaks on Windows (backslashes) and passes server paths through the template layer. | No path handling at all. |
| 24 | Medium | No security headers. | CSP, `nosniff`, `Referrer-Policy`, `Permissions-Policy` (camera limited to this origin). |

## E. Engineering and UX

| # | Severity | Problem in v1 | v2 |
|---|----------|---------------|----|
| 25 | Medium | Unpinned dependencies; standalone `keras` duplicates the Keras bundled with TensorFlow >= 2.16; `opencv-python` is the GUI build (needs libGL on servers). | Pinned ranges, headless OpenCV, separate runtime / training requirement files, Dockerfile. |
| 26 | Medium | Repo hygiene: empty `New Text Document.txt` files, orphaned `static/script.js` and `static/style.css` that reference elements that don't exist (`uploadDiv`, `mode` radios); weights and data not git-ignored. | Clean layout; proper `.gitignore` / `.dockerignore`. |
| 27 | Medium | No tests, no logging, no health check, no dataset documentation. | 84 automated tests, logging, `/healthz`, `data/README.md`, full README. |
| 28 | Medium | UI: no loading or error states, no face boxes, no preview, no accessibility (tabs, labels, live regions), `<video>` lacks `playsinline`, HTTPS requirement for cameras undocumented, no statement that results are probabilistic. | Redesigned single-page UI with overlay boxes, loading/error states, keyboard-accessible tabs, dark mode, mobile layout, and an explicit limitations notice. |

## Verification status of v2

* **Automated (80 tests; all pass, 2 are skipped where the Haar cascade file is unavailable):** face cropping and clamping, image decoding (EXIF, bombs, bad formats), the detection pipeline and verdict logic, label-order regression, metrics and threshold selection, dataset preparation including the no-leakage split (images and videos), and the HTTP API including degraded modes and error handling.
* **Browser-tested in Chromium:** upload flow, overlay alignment, webcam flow using a fake camera device (continuous and single-frame modes, no overlapping requests, clean stop, tab switching), degraded-mode page, dark mode and a 390 px-wide layout.
* **Not executable where v2 was written** (no TensorFlow, no network, no trained model): `deepfake/model.py`, `ml/train.py`, `ml/evaluate.py`, `DeepfakeClassifier` loading a real Keras file, the MTCNN detector, the Haar detector against real faces (this build lacked the cascade file), the Dockerfile and gunicorn. These were syntax-checked and written against the documented TensorFlow/Keras 3 APIs. Run `python -m ml.train` once on a small dataset to confirm they work in your environment.

## v2.1 follow-up: face detection quality

Reported after first use: boxes appeared on background foliage behind a portrait and labels were clipped at the image edge.

* **Cause:** OpenCV's Haar cascade fires on textured backgrounds and has no confidence score to filter on. In the reported photo the three false boxes were 38 %, 34 % and 22 % of the real face's width.
* **Fix:** added the **YuNet** detector (default when its model is downloaded: `python -m ml.download_models`), made the Haar fallback stricter (`minNeighbors` 6, small-box and duplicate suppression), added `MIN_FACE_SCORE`, and kept overlay labels inside the image.
* **Not verifiable where it was written:** the YuNet model itself and the Haar cascade could not be run (no network, cascade file absent). The adapter code is tested against OpenCV's documented output format, and the Haar clean-up is tested using the measured boxes from the reported photo.

## v2.2 follow-up: interface redesign

* New single-page interface (see "The interface" in the README) with an animated hero, a viewfinder-style analyzer, an animated result gauge and sections driven by the running model's real values.
* **Defect found and fixed while testing the redesign:** CSS `filter: drop-shadow(...)` on the gauge, the scan corners and an icon made Chromium's software compositor leave stale white tiles over unrelated cards after an analysis. All CSS filters were replaced with layered translucent shapes. Reproduced before the fix (strip brightness 244 vs 20) and verified after.
* **Defect found and fixed:** on mobile the open menu's links were not tappable (the panel was stacked behind its parent); the panel also overlapped the header when a status bar sat above it.
* **Documentation correction:** earlier versions of these notes said photos are "never written to disk". More precisely, the app never saves them; Flask may buffer a large upload in a temporary file while receiving it and deletes it automatically.
* **Verified in Chromium (41 scripted checks):** upload, error toasts, scanning/result states, no-face and multi-face results, live webcam loop (one request in flight at most, clean stop, tab switching), threshold explorer, FAQ accordion, offline mode, reduced motion, JavaScript disabled, 390 px layout without horizontal overflow. These browser checks are not part of the repository's test-suite.
