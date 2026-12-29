"""Upload the processed data (cleaned, features, metrics, dimensional model) to Hugging Face.

Run from the project folder after the notebooks and the model have finished:

    python upload_processed_data.py

The Hugging Face token is read from the environment variable HF_TOKEN and is never stored in this file.
Only new or changed files are transferred; files that are already on Hugging Face are skipped.
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

HF_REPO = "Uma0727/cfpb-complaints-processed"
UPLOADS = [
    ("data/clean/complaints", "clean"),
    ("data/features", "features"),
    ("data/metrics", "metrics"),
    ("data/model", "model"),
    ("data/reference", "reference"),
]


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Set it in the terminal first (see the instructions you were given).")
    api = HfApi(token=token)
    api.create_repo(HF_REPO, repo_type="dataset", exist_ok=True)
    for local, remote in UPLOADS:
        folder = Path(local)
        if not folder.exists() or not any(folder.rglob("*.*")):
            print(f"Skipped (not found or empty): {local}")
            continue
        print(f"Uploading {local} -> {remote}/ ...")
        api.upload_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=str(folder), path_in_repo=remote,
                          commit_message=f"Update {remote}")
    print(f"Done: https://huggingface.co/datasets/{HF_REPO}")


if __name__ == "__main__":
    main()
