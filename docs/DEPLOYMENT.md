# Deploying the Deepfake Detector

This guide covers two ways to put the app on the internet with HTTPS (browsers only allow webcam
access on HTTPS or `localhost`):

| | **A. Google Cloud Run** | **B. A VPS with Docker + Caddy** |
|---|---|---|
| Runs | Only while someone uses it (scales to zero) | Always on |
| Cost (checked Dec 2026, prices change) | Pay per use with a monthly free allowance; a card is required | DigitalOcean: 2 GiB / 1 vCPU about US$12 per month, 4 GiB / 2 vCPU about US$24 |
| First visit after idle | Slow (cold start: TensorFlow and the model must load, often 30 to 90 s) | Instant |
| HTTPS | Automatic | Automatic via Caddy (needs a domain name) |
| Good for | Portfolio demos with light traffic | A demo that must always respond fast |

Other platforms, briefly: Hugging Face **Docker Spaces now need a paid plan** to create (their docs say
"Gradio and Docker Spaces run on compute and require a paid plan"); free web-service tiers such as
Render's free instance have only 512 MB of RAM, which is too little for TensorFlow. If you need a free
host, the model can be converted to a lighter runtime (ONNX or TFLite) so the app no longer needs TensorFlow.

## 0. Pre-flight checklist (do this once, for both paths)

1. **Model files exist** in `models/`:
   `deepfake_model.keras`, `deepfake_model.json` and (recommended) `face_detection_yunet_2023mar.onnx`
   (`python -m ml.download_models`). The Docker build stops with an error if the first two are missing.
2. **Tests pass:** `python -m unittest discover`.
3. **Pin your library versions** so the server loads your model with the same TensorFlow/Keras you trained with.
   With your virtual environment active, save `pip freeze > constraints.txt` in the project folder.
   The Dockerfile uses it automatically if present.
4. **Optional but recommended, if you have Docker Desktop:** test the image on your PC.
   ```
   docker build -t deepfake-detector .
   docker run --rm -p 8000:8000 deepfake-detector
   ```
   Open http://localhost:8000. You should see "Engine online". (`localhost` allows the camera without HTTPS.)
5. **Decide who may use it.** A public URL lets anyone upload photos and consume your compute.
   See "Safety and cost" below before sharing the link widely.

## A. Google Cloud Run

1. **Create a Google Cloud project and enable billing** (console.cloud.google.com, a card is required;
   Google offers new customers free credits). Install the `gcloud` CLI and run `gcloud init`.
2. **Select the project and enable the services:**
   ```
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```
3. **Deploy from the project folder** (the one containing the `Dockerfile`), as one line:
   ```
   gcloud run deploy deepfake-detector --source . --region asia-south1 --memory 2Gi --cpu 2 --concurrency 4 --timeout 120 --max-instances 2 --cpu-boost --allow-unauthenticated
   ```
   * Answer `Y` if asked to create an Artifact Registry repository.
   * The first build takes several minutes (TensorFlow is large). `.gcloudignore` makes sure your git-ignored
     `models/` folder is uploaded with the code.
   * `asia-south1` is Mumbai, closest to India. The free allowance is applied as a spending discount at the
     cheapest region's prices, so it stretches less far in pricier regions.
   * Drop `--allow-unauthenticated` to keep the service private (only people you grant access can open it).
4. **If the build fails with a permissions error**, grant the build role once and retry:
   ```
   gcloud projects describe YOUR_PROJECT_ID --format="value(projectNumber)"
   gcloud projects add-iam-policy-binding YOUR_PROJECT_ID --member=serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com --role=roles/run.builder
   ```
5. **Open the URL** that the command prints (`https://deepfake-detector-xxxx.a.run.app`). The first visit after
   idle is slow while the model loads. Then run the checks in "After deploying".
6. **Update later:** run the same `gcloud run deploy ...` command again.
7. **Always-on for a presentation or interview:** avoid cold starts by keeping one instance warm, then turn it off again.
   ```
   gcloud run services update deepfake-detector --region asia-south1 --min-instances 1
   gcloud run services update deepfake-detector --region asia-south1 --min-instances 0
   ```
   A warm instance is billed continuously (roughly US$25 per month at 2 vCPU / 2 GiB using the idle rates on
   Google's pricing page), so a VPS is cheaper if you need it on permanently.
8. **Delete when finished:** `gcloud run services delete deepfake-detector --region asia-south1`.

Free-allowance rule of thumb (request-based billing, from Google's pricing page): 180,000 vCPU-seconds and
360,000 GiB-seconds per month, i.e. roughly 25 hours of billed instance time at 2 vCPU / 2 GiB before any charge.
Live webcam mode sends about two requests per second, so a 5-minute session costs only a few minutes of that.

## B. A VPS with Docker and Caddy

1. **Create the server.** Ubuntu 24.04, at least 2 GiB RAM (4 GiB is comfortable; TensorFlow plus the model
   typically needs a good part of 2 GiB, so check with `docker stats` and add swap if it is tight).
   Choose a region near your users (DigitalOcean has Bangalore). Add your SSH key.
2. **Get a domain name** and create an **A record** pointing to the server's IP address
   (for example `detector.yourdomain.com`). A free dynamic-DNS subdomain also works. HTTPS certificates
   need a real hostname.
3. **Prepare the server:**
   ```
   ssh root@SERVER_IP
   ufw allow OpenSSH && ufw allow 80 && ufw allow 443 && ufw --force enable
   curl -fsSL https://get.docker.com | sh
   ```
   If the provider has its own cloud firewall, allow ports 22, 80 and 443 there too.
   *Optional swap for a 2 GiB server:*
   `fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile && echo '/swapfile none swap sw 0 0' >> /etc/fstab`
4. **Copy the project from your PC** (from the project folder; works in PowerShell, CMD and bash with OpenSSH):
   ```
   ssh root@SERVER_IP "mkdir -p /opt/deepfake-detector"
   scp -r app deepfake models wsgi.py requirements.txt constraints.txt Dockerfile docker-compose.yml Caddyfile .dockerignore root@SERVER_IP:/opt/deepfake-detector/
   ```
   (Leave out `constraints.txt` if you did not create it.) `models/` is not in git, so copy it explicitly like this.
5. **Start it:**
   ```
   ssh root@SERVER_IP
   cd /opt/deepfake-detector
   echo "DOMAIN=detector.yourdomain.com" > .env
   docker compose up -d --build
   docker compose logs -f app
   ```
   Wait for the log line `Loaded model ...`. Caddy fetches the HTTPS certificate automatically the first time.
6. **Open** `https://detector.yourdomain.com` and run the checks below.
7. **Update later:** `scp` the changed files again, then `docker compose up -d --build` on the server.
8. **Stop paying:** *destroy* the server in the provider's panel when finished. Providers generally keep billing a powered-off server.
9. **Make it private (optional):** uncomment the `basic_auth` block in `Caddyfile`, set a password hash, then `docker compose up -d`.

## After deploying: checks

1. `https://YOUR-URL/healthz` returns `{"detector":"yunet","model_loaded":true,"status":"ok"}`
   (`503` means the model or detector failed to load; read the logs).
2. The page shows **Engine online**, and the footer names the detector you expect (`yunet`).
3. Upload a photo and confirm a verdict. Try the **Webcam** tab (this proves HTTPS works).
4. Watch memory during a live webcam session: `docker stats --no-stream` (VPS) or Cloud Run's metrics.
   If Cloud Run logs "Memory limit exceeded", redeploy with `--memory 4Gi`.

## Safety and cost

* **Anyone with the URL can use your server.** On Cloud Run keep `--max-instances` low (the example uses 2),
  create a **budget alert** (Billing, Budgets and alerts), and consider omitting `--allow-unauthenticated`.
  On a VPS use the Caddy `basic_auth` block, or put Cloudflare in front for rate limiting.
* **Privacy:** the app never saves photos, but your platform's request logs can contain IP addresses. If other
  people will upload photos, tell them what happens to them.
* Never commit `.env` or any credentials. Leave `FLASK_DEBUG` unset in production.
* The app has no login or rate limiting of its own.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Page says **Engine offline** | The model failed to load. Read the logs (`docker compose logs app`, or Cloud Run logs). Usually the model files are missing, or the server's TensorFlow differs from the one you trained with: create `constraints.txt` from `pip freeze` and rebuild. |
| Docker build stops with `models/... is missing` | Train a model (or copy your `models/` folder) before building. |
| First request very slow or times out on Cloud Run | Cold start. Wait about a minute and retry, or use `--min-instances 1`. |
| Cloud Run: "container failed to start and listen on the port" | Open the logs for the real error. The Dockerfile already listens on `$PORT`. A memory error means use `--memory 4Gi`. |
| Webcam button says the camera is blocked or needs HTTPS | Use the `https://` address, and allow the camera in the browser's address bar. |
| Caddy cannot get a certificate | The DNS A record doesn't point at the server yet, or ports 80/443 are blocked (server firewall or the provider's cloud firewall). |
| Works locally, fails on the server | Version drift (see the first row), or a file missing from the copy step. |

## Hugging Face Docker Space (needs a paid plan)

Put this block at the very top of `README.md` in the Space repository, push the project including
`models/` (large files need Hugging Face's large-file storage), and the Space builds from the `Dockerfile`:

```
---
title: Deepfake Detector
sdk: docker
app_port: 8000
---
```
