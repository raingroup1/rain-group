"""
face_utils.py
Core face-encoding and matching engine for the Photo Finder app.

Design notes:
- Uses DeepFace instead of `face_recognition`(dlib) because dlib requires a
  C++/cmake compile step that is fragile on Hugging Face Spaces' default
  Python SDK builder. DeepFace ships pip-installable, CPU-friendly models.
- Model: "SFace" (OpenCV-based, ONNX). It's one of the fastest DeepFace
  models on CPU with solid accuracy -- a good fit for the free HF Spaces
  CPU tier and 1000+ photo collections. Swap MODEL_NAME to "Facenet512"
  or "ArcFace" for higher accuracy at the cost of speed if you have a
  paid/GPU Space.
- Detector: "opencv" -- fastest detector backend, no extra model download,
  good enough for reasonably clear event photos. Use "retinaface" or
  "mtcnn" for tricky angles/lighting if you can afford the extra latency.
"""

import os
import pickle
from typing import List, Dict, Optional

import numpy as np
from deepface import DeepFace

MODEL_NAME = "SFace"
DETECTOR_BACKEND = "opencv"

# DeepFace's published default cosine-distance threshold for SFace.
# Lower distance = stricter/more-confident match.
# Tune this if you're getting too many/few matches for your photo set.
MATCH_THRESHOLD = 0.593


def get_embeddings(img_path: str) -> Optional[List[list]]:
    """
    Detect all faces in an image and return their embeddings.
    Returns None if no face could be detected (or the file is unreadable).
    """
    try:
        reps = DeepFace.represent(
            img_path=img_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
        )
        return [r["embedding"] for r in reps]
    except Exception:
        # Covers: no face detected, corrupt image, unsupported format, etc.
        return None


def cosine_distance(a: list, b: list) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    return 1 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_event_index(photo_paths: List[str], progress_callback=None) -> Dict[str, list]:
    """
    Scan every event photo ONCE and cache the face embedding(s) found in it.
    This is the expensive step -- run it once as an admin action, not per user.

    Returns: {photo_path: [embedding_1, embedding_2, ...]}  (one entry per detected face)
    Photos with zero detectable faces are simply omitted.
    """
    index: Dict[str, list] = {}
    total = max(len(photo_paths), 1)

    for i, path in enumerate(photo_paths):
        embeddings = get_embeddings(path)
        if embeddings:
            index[path] = embeddings
        if progress_callback:
            progress_callback((i + 1) / total, f"Encoding {i + 1}/{total}: {os.path.basename(path)}")

    return index


def save_index(index: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(index, f)


def load_index(in_path: str) -> dict:
    if not os.path.exists(in_path):
        return {}
    with open(in_path, "rb") as f:
        return pickle.load(f)


def find_matches(selfie_path: str, index: dict, threshold: float = MATCH_THRESHOLD) -> List[str]:
    """
    Compare a user's selfie against the pre-computed event index.
    Raises ValueError("NO_FACE_IN_SELFIE") if no face is found in the selfie.
    Returns a list of matching photo paths (a photo matches if ANY face in it
    is within `threshold` cosine distance of the selfie's primary face).
    """
    selfie_embeddings = get_embeddings(selfie_path)
    if not selfie_embeddings:
        raise ValueError("NO_FACE_IN_SELFIE")

    # If multiple faces appear in the selfie (e.g. background people),
    # use the first detected face -- DeepFace returns the largest/most
    # confident detection first in practice.
    selfie_emb = selfie_embeddings[0]

    matches = []
    for photo_path, face_embeddings in index.items():
        for emb in face_embeddings:
            if cosine_distance(selfie_emb, emb) <= threshold:
                matches.append(photo_path)
                break  # no need to check other faces in this photo

    return matches
