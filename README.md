# Deepfake Detector

A Flask web app that finds faces in a photo or a live webcam feed and estimates, for each
face, how likely it is to be AI-manipulated. A transfer-learning classifier (EfficientNetB0
by default) scores face crops; the browser draws the results on top of the image or video.

* **Upload** a JPEG / PNG / WebP / BMP (drag and drop, browse, or paste with Ctrl+V), or use the **webcam** (runs in the browser; frames are analysed continuously or on demand).
* Per-face **fake probability**, a three-way verdict (*likely fake / likely real / inconclusive*) and a **no face found** state.
* Photos are **never saved** by the app: they are decoded and analysed in memory and then discarded. (While a large upload is being received, Flask may briefly buffer it in a temporary file, which is deleted automatically.)
* A complete **data preparation → training → evaluation → serving** workflow, with the model's class order, decision threshold and crop margin stored next to the model so training and serving can't drift apart.

> **Read this first.** Deepfake detection is an open research problem. A model only recognises the kinds of manipulation (and image quality) it was trained on, and it can be wrong in both directions. Treat the output as a probabilistic hint, never as proof, and never as the sole basis for a decision about a person. Measure it on the `test` split of *your* data (`python -m ml.evaluate`) before trusting it.

## Quick start

Python 3.10 – 3.12 is recommended (TensorFlow's supported range).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-train.txt   # use requirements.txt if you only want to serve a model
python -m ml.download_models         # recommended: accurate YuNet face detector (230 KB, needs internet once)
python run.py                        # http://127.0.0.1:5000
```

Without a trained model the page loads and tells you what is missing (`/healthz` returns `503`).
Train one with the steps below, or drop an existing model into `models/`.

## Training your own model

**1. Organise raw data** (images and/or videos; folder names must be exactly `real` and `fake`):

```
raw/
  real/   a.jpg  b.png  clip1.mp4 ...
  fake/   c.jpg  d.webp clip2.mp4 ...
```

**2. Extract face crops and split** (train 70 % / val 15 % / test 15 %, **split per source file**).
Run `python -m ml.download_models` first, so the training crops and the web app use the same detector:

```bash
python -m ml.prepare_data --raw raw --out data
# useful options: --frames-per-video 10  --margin 0.2  --detector auto|yunet|haar|mtcnn  --max-faces 1
```

If your images are *already* face crops (many public face datasets are), add `--assume-cropped`
to skip detection (your images are only resized). `--margin` is then not applied to them; it is
recorded and used later when the web app crops *detected* faces, so pick a value that makes those
crops resemble your images' framing (try `--margin 0.4`) and re-check accuracy on the test split.

**3. Train** (two phases: head on a frozen backbone, then fine-tuning):

```bash
python -m ml.train --data data
# options: --backbone efficientnetb0|mobilenetv2|xception  --epochs-head 5  --epochs-finetune 15
#          --batch-size 32  --unfreeze 30  --weights imagenet|none
```

This writes `models/deepfake_model.keras` and `models/deepfake_model.json` (class order, input
size, **decision threshold chosen on the validation set**, face margin, validation/test metrics).
A GPU helps a lot (Google Colab's free GPU is fine); on CPU use `--backbone mobilenetv2`.
To check the whole pipeline quickly and offline: `--weights none --epochs-head 1 --epochs-finetune 0`.

**4. Evaluate on the untouched test split:**

```bash
python -m ml.evaluate --data data --split test --save
```

**5. Serve:** `python run.py`.

### Where to get data

Common research datasets are FaceForensics++, Celeb-DF and the DFDC (videos), plus various
"real vs. AI-generated faces" image sets on Kaggle. Check each dataset's licence and access
terms. A model trained on one manipulation method often generalises poorly to others, so mix
sources if you can, and always evaluate on data the model has never seen.

### Using a model trained with the old (v1) code

Put the `.h5` in `models/` and add a sidecar next to it (same name, `.json`) describing how v1 trained it:

```json
{"classes": ["fake", "real"], "input_size": 224, "input_range": "0-1",
 "threshold": 0.5, "face_margin": 0.0, "backbone": "vgg16-legacy"}
```

then run with `MODEL_PATH=models/deepfake_model.h5`. (`classes` assumes folders named `fake`/`real`
were used, which orders them alphabetically.) Retraining with this version is strongly recommended.

## Configuration

All settings are environment variables; defaults are sensible for local use.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/deepfake_model.keras` | Model file; metadata is read from the `.json` next to it |
| `FACE_DETECTOR` | `auto` | `auto` = YuNet if its model file is present, else Haar · `yunet` · `haar` · `mtcnn` (`pip install mtcnn`; slower) |
| `MIN_FACE_SIZE` | `48` | Smallest face (pixels) to consider |
| `MIN_FACE_SCORE` | `0.9` | Confidence cut-off for YuNet / MTCNN detections (raise it to remove false boxes, lower it to find more faces) |
| `HAAR_MIN_RELATIVE_SIZE` | `0.5` | Haar only: drop detections smaller than this fraction of the largest face (`0` disables) |
| `YUNET_MODEL_PATH` | `models/face_detection_yunet_2023mar.onnx` | Where the YuNet model lives |
| `MAX_FACES` | `10` | Faces analysed per image (largest first) |
| `MAX_IMAGE_SIDE` | `1280` | Larger images are downscaled before detection |
| `MAX_UPLOAD_MB` | `8` | Upload size limit |
| `UNCERTAIN_BAND` | `0.10` | Scores within ±band of the threshold are "inconclusive" |
| `THRESHOLD` | *(from model)* | Override the model's calibrated threshold |
| `HAAR_CASCADE_PATH` | *(bundled)* | Path to `haarcascade_frontalface_default.xml` if OpenCV doesn't bundle it |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | Dev server bind address (`run.py`) |
| `FLASK_DEBUG` | `0` | `1` enables Flask debug mode (development only) |
| `LOG_LEVEL` | `INFO` | Python log level |

## API

`POST /api/detect` — `multipart/form-data` with the image in the `file` field.

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:5000/api/detect
```

```jsonc
{
  "ok": true,
  "image": {"width": 1024, "height": 768},          // size of the analysed (possibly downscaled) image
  "faces": [{
    "box": {"x": 0.31, "y": 0.18, "w": 0.22, "h": 0.30},   // normalised 0..1
    "face_score": 1.0,                                      // detector confidence (Haar: always 1)
    "fake_probability": 0.9312,
    "label": "fake"                                         // fake | real | uncertain
  }],
  "overall": {"label": "fake", "fake_probability": 0.9312, "faces_found": 1},   // label may be "no_face"
  "meta": {"model": "efficientnetb0", "detector": "haar", "threshold": 0.47,
           "uncertain_band": 0.1, "detect_ms": 12.3, "classify_ms": 48.9}
}
```

Errors are JSON `{"ok": false, "error": "..."}` with status `400` (bad/missing image), `413` (too large),
`415` (unsupported format) or `503` (model not loaded). `GET /healthz` returns `200` when ready, `503` otherwise.

## The interface

A single dark, motion-rich page, built with plain HTML/CSS/JavaScript (ES modules, no build step, no CDN):

* **Hero:** kinetic headline, a WebGL background shader and a 3D point-cloud head that is scanned and locked onto. It is an illustration only and uses no real data.
* **Analyzer:** a viewfinder with a laser sweep while scanning, animated bracket boxes that lock onto each face and glide between frames in live mode, a result gauge that shows your model's real *real / inconclusive / fake* zones, and live latency telemetry.
* **Pipeline and model sections** show the values of the model that is actually running, and the evaluation numbers from `python -m ml.evaluate --save` (nothing is invented: without those numbers the page says so).
* **Accessibility and robustness:** keyboard-operable tabs and accordion, visible focus, `prefers-reduced-motion` support, readable with JavaScript off, a clear offline state when the model isn't loaded, mobile layout.
* The page's Content-Security-Policy allows only same-origin scripts and styles, so there are **no inline styles or scripts**; keep it that way when editing (set styles from JavaScript with `element.style`, or add classes).
* Avoid CSS `filter` on animated or persistent elements: in Chromium's software-rendering mode it can leave stale white tiles elsewhere on the page. Glows here are built from translucent layers instead.

## Face detection

| Detector | Accuracy | Notes |
|---|---|---|
| **YuNet** (`yunet`, default once downloaded) | High | Ships with OpenCV, no extra Python package, real-time on CPU, handles small and non-frontal faces. Needs `python -m ml.download_models` once. |
| **Haar** (`haar`, fallback) | Basic | Frontal faces only and prone to false boxes on textured backgrounds such as foliage. The app removes boxes much smaller than the largest face (`HAAR_MIN_RELATIVE_SIZE`), which suppresses most false hits but also drops tiny background faces in group photos. |
| **MTCNN** (`mtcnn`) | Good | `pip install mtcnn`; slower, so live webcam mode gets choppy on CPU. |

The footer of the page shows which detector is active. Tuning: extra boxes → raise `MIN_FACE_SCORE` (YuNet/MTCNN) or `MIN_FACE_SIZE`; missed faces → lower them. If you switch detectors after training, crops change slightly (the crop margin absorbs most of it), so re-check accuracy with `python -m ml.evaluate`; for the cleanest results run `ml.prepare_data` and train with the detector you will serve with.

## Project layout

```
app/            Flask app: factory, routes, safe image decoding, template, static files
  static/js/    ES modules: fx/ (hero WebGL + 3D scan, reveals), ui/ (gauge, nav, FAQ, model card), workbench/ (analyzer)
deepfake/       shared core: face detection + cropping, model metadata/classifier, pipeline, metrics, Keras model
ml/             prepare_data.py · train.py · evaluate.py · download_models.py
tests/          84 unit/integration tests (no TensorFlow needed)
docs/           ASSESSMENT.md (what was wrong with v1 and how v2 fixes it) · DEPLOYMENT.md (Cloud Run and VPS guides)
models/ data/   trained artefacts and datasets (git-ignored)
```

## Tests

```bash
python -m unittest discover -v     # needs scikit-learn (requirements-train.txt), not TensorFlow
```

## Deployment

Step-by-step guides for **Google Cloud Run** (pay per use) and an **always-on VPS with Docker + Caddy** are in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md), including a pre-flight checklist, post-deploy checks, cost and safety notes,
and troubleshooting. Key facts:

* **Browsers only allow camera access on HTTPS or `localhost`**, so use a host that provides HTTPS.
* The image needs `models/deepfake_model.keras` and `.json` at build time (they are git-ignored, so copy or upload them explicitly; `.gcloudignore` and the Dockerfile handle this). The build stops with a clear message if they are missing.
* Plan for **at least 2 GiB of RAM** (TensorFlow is heavy). Free web tiers with 512 MB are too small, and Hugging Face Docker Spaces now require a paid plan.
* Run **one gunicorn worker** with threads (the Dockerfile does): each worker would load its own copy of the model.
* Save `pip freeze > constraints.txt` before building so the server uses the TensorFlow/Keras versions you trained with.
* The API has no authentication or rate limiting. For a public deployment, cap instances / add a password or rate limiting at the proxy.
* `opencv-python-headless` is pinned below 5 because OpenCV 5.x wheels no longer include the Haar cascade file the fallback detector uses.
