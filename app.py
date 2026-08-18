"""
app.py
Face Recognition-based Photo Distribution Web App.

Two tabs:
  1. "Find My Photos" (attendee-facing) -- upload/take a selfie, get back
     only the event photos that contain their face, downloadable as a ZIP.
  2. "Admin / Event Setup" (organizer-facing, password protected) -- load
     event photos (ZIP upload or public Google Drive folder) and build the
     pre-computed face index once so per-user searches are instant.
"""

import os
import glob
import tempfile
import zipfile

import gradio as gr

from face_utils import build_event_index, save_index, load_index, find_matches
from gdrive_utils import download_drive_folder

# ---------------------------------------------------------------------------
# Config / storage layout
#
# NOTE on persistence: Hugging Face Spaces' FREE tier gives you ephemeral
# disk -- everything here is wiped whenever the Space restarts/sleeps.
# For a real event you have two options:
#   (a) Rebuild the index at the start of each session (fine for <1000
#       photos, takes a few minutes), or
#   (b) Enable HF Spaces' paid "Persistent Storage" add-on and point
#       APP_DATA_DIR at the mounted /data volume (see README).
# ---------------------------------------------------------------------------
BASE_DIR = os.environ.get("APP_DATA_DIR", "./event_data")
PHOTOS_DIR = os.path.join(BASE_DIR, "photos")
INDEX_PATH = os.path.join(BASE_DIR, "index.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(PHOTOS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Set this as a "Secret" in your Space settings -- never hardcode it.
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "changeme")

IMAGE_GLOBS = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _collect_photo_paths():
    paths = []
    for pattern in IMAGE_GLOBS:
        paths.extend(glob.glob(os.path.join(PHOTOS_DIR, "**", pattern), recursive=True))
    return sorted(set(paths))


def _zip_matches(matches):
    out_zip = os.path.join(RESULTS_DIR, next(tempfile._get_candidate_names()) + ".zip")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in matches:
            zf.write(path, arcname=os.path.basename(path))
    return out_zip


def index_status():
    idx = load_index(INDEX_PATH)
    n_photos = len(_collect_photo_paths())
    if not idx:
        return f"📁 **{n_photos}** photos currently loaded. ⚠️ No face index built yet."
    return f"📁 **{n_photos}** photos loaded. ✅ Index ready — **{len(idx)}** photos are searchable."


# ---------------------------------------------------------------------------
# Admin actions
# ---------------------------------------------------------------------------
def extract_zip(zip_file, progress=gr.Progress()):
    if zip_file is None:
        return "⚠️ Please upload a ZIP file of event photos first."
    progress(0, desc="Extracting ZIP...")
    try:
        with zipfile.ZipFile(zip_file.name, "r") as z:
            z.extractall(PHOTOS_DIR)
    except zipfile.BadZipFile:
        return "❌ That file isn't a valid ZIP archive."
    n = len(_collect_photo_paths())
    return f"✅ Extracted photos. **{n}** images found in the library. Now click 'Build / Rebuild Face Index'."


def pull_from_drive(folder_url, progress=gr.Progress()):
    if not folder_url or "drive.google.com" not in folder_url:
        return "⚠️ Please paste a valid public Google Drive **folder** link (Anyone with the link → Viewer)."
    progress(0, desc="Downloading from Google Drive...")
    try:
        download_drive_folder(folder_url, PHOTOS_DIR)
    except Exception as e:
        return f"❌ Google Drive download failed: {e}\n\nMake sure the folder is shared as 'Anyone with the link'."
    n = len(_collect_photo_paths())
    return f"✅ Downloaded from Drive. **{n}** images found in the library. Now click 'Build / Rebuild Face Index'."


def build_index(password, progress=gr.Progress()):
    if password != ADMIN_PASSWORD:
        return "❌ Incorrect admin password."

    photo_paths = _collect_photo_paths()
    if not photo_paths:
        return "⚠️ No photos found yet. Upload a ZIP or pull from Drive first."

    def cb(frac, desc):
        progress(frac, desc=desc)

    index = build_event_index(photo_paths, progress_callback=cb)
    save_index(index, INDEX_PATH)

    faces_found = sum(len(v) for v in index.values())
    skipped = len(photo_paths) - len(index)
    msg = (
        f"✅ Index built successfully.\n\n"
        f"- Photos with at least one detectable face: **{len(index)} / {len(photo_paths)}**\n"
        f"- Total faces encoded: **{faces_found}**\n"
    )
    if skipped:
        msg += f"- ⚠️ {skipped} photo(s) had no detectable face and were skipped (blurry/no people/etc.)\n"
    msg += "\nAttendees can now search on the 'Find My Photos' tab."
    return msg


# ---------------------------------------------------------------------------
# Attendee action
# ---------------------------------------------------------------------------
def find_my_photos(selfie, progress=gr.Progress()):
    if selfie is None:
        return [], None, "⚠️ Please upload or capture a selfie first."

    index = load_index(INDEX_PATH)
    if not index:
        return [], None, "⚠️ The event organizer hasn't built the photo index yet. Please check back later."

    progress(0.2, desc="Detecting your face...")
    try:
        matches = find_matches(selfie, index)
    except ValueError:
        return [], None, "❌ No face was detected in your selfie. Try a clearer, front-facing, well-lit photo."
    except Exception as e:
        return [], None, f"❌ Something went wrong while processing your selfie: {e}"

    if not matches:
        return [], None, "🔍 No matching photos found yet. Try a different selfie, or check back after more photos are added."

    progress(0.8, desc="Packaging your photos into a ZIP...")
    zip_path = _zip_matches(matches)
    progress(1.0, desc="Done!")
    return matches, zip_path, f"🎉 Found **{len(matches)}** photo(s) with your face!"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Event Photo Finder") as demo:
    gr.Markdown(
        "# 📸 Event Photo Finder\n"
        "Find and download only the event photos *you're* actually in — powered by face recognition."
    )

    with gr.Tab("🙋 Find My Photos"):
        gr.Markdown("Upload a clear, front-facing selfie (or use your webcam), then search.")
        selfie_input = gr.Image(type="filepath", label="Your Selfie", sources=["upload", "webcam"])
        search_btn = gr.Button("🔎 Find My Photos", variant="primary")
        status_out = gr.Markdown()
        gallery_out = gr.Gallery(label="Your Matched Photos", columns=4, height="auto")
        zip_out = gr.File(label="⬇️ Download All as ZIP")

        search_btn.click(
            fn=find_my_photos,
            inputs=[selfie_input],
            outputs=[gallery_out, zip_out, status_out],
        )

    with gr.Tab("🔧 Admin / Event Setup"):
        gr.Markdown(
            "Load event photos here, then build the face index **once**. "
            "Re-run 'Build / Rebuild Index' any time you add more photos."
        )
        admin_pw = gr.Textbox(label="Admin Password", type="password")

        with gr.Row():
            with gr.Column():
                gr.Markdown("**Option A — Upload a ZIP of photos**")
                zip_input = gr.File(label="Event Photos (.zip)", file_types=[".zip"])
                zip_btn = gr.Button("Extract ZIP")
            with gr.Column():
                gr.Markdown(
                    "**Option B — Pull from a public Google Drive folder**\n\n"
                    "Folder must be shared as *'Anyone with the link → Viewer'*."
                )
                drive_input = gr.Textbox(label="Google Drive Folder Link", placeholder="https://drive.google.com/drive/folders/...")
                drive_btn = gr.Button("Download from Drive")

        load_status = gr.Markdown()

        build_btn = gr.Button("⚙️ Build / Rebuild Face Index", variant="primary")
        build_status = gr.Markdown()

        refresh_btn = gr.Button("↻ Refresh Status")
        status_display = gr.Markdown(index_status())

        zip_btn.click(fn=extract_zip, inputs=[zip_input], outputs=[load_status])
        drive_btn.click(fn=pull_from_drive, inputs=[drive_input], outputs=[load_status])
        build_btn.click(fn=build_index, inputs=[admin_pw], outputs=[build_status])
        refresh_btn.click(fn=index_status, outputs=[status_display])

if __name__ == "__main__":
    demo.queue().launch()
