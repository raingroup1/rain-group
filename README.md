---
title: Event Photo Finder
emoji: 📸
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# 📸 Event Photo Finder — Face Recognition Photo Distribution

Attendees upload a selfie, the app finds every event photo their face
appears in, and lets them download exactly those photos as a ZIP.
Organizers load photos once (ZIP upload or a public Google Drive folder)
and build a pre-computed face index so every subsequent search is fast.

## How it works

| Step | What happens |
|---|---|
| 1. Admin loads photos | ZIP upload **or** public Google Drive folder link |
| 2. Admin builds index | Every photo is scanned once with DeepFace; face embeddings are cached to `index.pkl` |
| 3. Attendee uploads selfie | Their face embedding is compared against the cached index (fast — no rescanning) |
| 4. Results | Matched photos shown in a gallery + downloadable as one ZIP |

## Files

- `app.py` — Gradio UI and orchestration
- `face_utils.py` — face embedding, indexing, and matching (DeepFace)
- `gdrive_utils.py` — public Google Drive folder downloader (via `gdown`, no OAuth)
- `requirements.txt` — pinned dependencies

---

## Step-by-step: Deploying to Hugging Face Spaces (Free Tier)

1. **Create the Space**
   - Go to https://huggingface.co/new-space
   - Choose an owner/name, set **SDK = Gradio**, **Hardware = CPU basic (free)**
   - Visibility: Public or Private, your choice

2. **Push the files**
   - Clone the empty Space repo Hugging Face gives you:
     ```bash
     git clone https://huggingface.co/spaces/<your-username>/<your-space-name>
     cd <your-space-name>
     ```
   - Copy in `app.py`, `face_utils.py`, `gdrive_utils.py`, `requirements.txt`, `README.md`
   - Commit and push:
     ```bash
     git add .
     git commit -m "Initial deploy: face recognition photo finder"
     git push
     ```
   - The Space will automatically build (installing DeepFace/TensorFlow takes several minutes on first build — this is normal).

3. **Set your admin password as a Secret** (don't hardcode it)
   - In your Space → **Settings → Variables and secrets → New secret**
   - Name: `ADMIN_PASSWORD`, Value: something only you know

4. **Load your event photos**
   - Open your live Space → **Admin / Event Setup** tab
   - Either upload a ZIP of your 1000+ photos, or paste a public Google Drive folder link (see below)

5. **Build the index**
   - Enter your admin password → click **Build / Rebuild Face Index**
   - For ~1000 photos on the free CPU tier, expect roughly 15–40 minutes depending on photo resolution (each photo is only scanned once, ever)
   - Tip: resize very large photos beforehand (e.g. max 1600px on the long edge) to speed this up a lot

6. **Share the link**
   - Send attendees the Space URL → they go to **Find My Photos**, upload a selfie, get their matches

### ⚠️ Free tier storage caveat

Hugging Free Spaces' free CPU tier uses **ephemeral disk** — your uploaded
photos and the built index are wiped whenever the Space restarts or goes
to sleep after inactivity. Two ways to handle this:

- **Simplest**: keep your Google Drive folder link handy and just re-run
  "Download from Drive" → "Build Index" after a restart (a few minutes of
  admin work, no code changes).
- **Robust**: enable Spaces' paid **Persistent Storage** add-on (Settings →
  Persistent Storage) and set the Space variable `APP_DATA_DIR=/data` so
  photos and the index survive restarts.

---

## Google Drive Integration (no OAuth / no service account)

This app uses [`gdown`](https://github.com/wkentaro/gdown) to pull files
straight from a **publicly shared** Google Drive folder — zero API setup.

1. In Google Drive, right-click your event photos folder → **Share**
2. Change access to **"Anyone with the link"** → role **Viewer**
3. Copy the folder link (looks like `https://drive.google.com/drive/folders/1AbCдефXYZ...`)
4. Paste it into the Admin tab's Google Drive field and click **Download from Drive**

### If you need a *private* folder instead

Public sharing isn't always acceptable. For a private folder, swap
`gdrive_utils.py` for the official Google Drive API with a **service
account**:

1. Create a Google Cloud project → enable the **Drive API**
2. Create a Service Account → generate a JSON key
3. Share your Drive folder with the service account's email (found in the JSON, `client_email`) as **Viewer**
4. Store the JSON key as an HF Spaces **Secret** (e.g. `GDRIVE_SA_JSON`)
5. Replace `download_drive_folder()` with a version using `google-api-python-client`:
   ```python
   from google.oauth2 import service_account
   from googleapiclient.discovery import build
   import json, os

   creds_dict = json.loads(os.environ["GDRIVE_SA_JSON"])
   creds = service_account.Credentials.from_service_account_info(
       creds_dict, scopes=["https://www.googleapis.com/auth/drive.readonly"]
   )
   drive = build("drive", "v3", credentials=creds)
   results = drive.files().list(
       q=f"'{FOLDER_ID}' in parents and trashed=false",
       fields="files(id, name)"
   ).execute()
   # then download each file with drive.files().get_media(fileId=...)
   ```
   This is more setup but works for private folders and gives you finer
   control (pagination, filtering by file type, etc.).

---

## Tuning accuracy vs. speed

In `face_utils.py`:

- `MODEL_NAME = "SFace"` — fastest, good for CPU/free tier. Swap to
  `"Facenet512"` or `"ArcFace"` for noticeably better accuracy if you can
  afford slower indexing (or run on GPU hardware).
- `DETECTOR_BACKEND = "opencv"` — fastest face detector. Swap to
  `"retinaface"` or `"mtcnn"` for better detection on angled faces, dim
  lighting, or partially obscured faces (slower).
- `MATCH_THRESHOLD` — lower = stricter matching (fewer false positives,
  risk of missing real matches), higher = looser (more matches, risk of
  false positives). Default `0.593` is DeepFace's published default for
  SFace + cosine distance; tune based on real results from your event.

## Known limitations

- Group photos with many small/blurry faces are harder to match reliably — consider a stricter threshold for large group shots.
- Sunglasses, masks, extreme angles, or very poor lighting reduce match quality (inherent to all face recognition, not a bug).
- The free CPU tier is single-threaded for inference — indexing 1000+ photos takes real time; this is a one-time admin cost, not a per-user cost.
- No user authentication is implemented beyond the admin password — anyone with the Space link can upload a selfie and search. Add attendee-level auth if privacy requirements demand it.
