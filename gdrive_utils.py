"""
gdrive_utils.py
Pulls event photos from a PUBLIC Google Drive folder without any OAuth
or service-account setup, using `gdown`.

Requirement: the folder must be shared as "Anyone with the link -> Viewer".
This is the simplest zero-config option for a free/open-source project.
For private/enterprise folders you'd swap this for the Google Drive API
with a service account -- see the README for that upgrade path.
"""

import os
from typing import List

import gdown

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def download_drive_folder(folder_url: str, output_dir: str) -> List[str]:
    """
    Downloads every file in a public Google Drive folder into `output_dir`.
    Returns the list of downloaded image file paths.
    """
    os.makedirs(output_dir, exist_ok=True)

    gdown.download_folder(
        url=folder_url,
        output=output_dir,
        quiet=False,
        use_cookies=False,
    )

    image_paths = []
    for root, _dirs, filenames in os.walk(output_dir):
        for fn in filenames:
            if fn.lower().endswith(IMAGE_EXTS):
                image_paths.append(os.path.join(root, fn))
    return image_paths
