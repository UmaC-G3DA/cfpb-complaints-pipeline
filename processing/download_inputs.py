"""Download what the processing run needs, into the folders the processing scripts read.

From the processed dataset (Uma0727/cfpb-complaints-processed):
    clean/      -> data/clean/complaints     all cleaned months (the model needs every month)
    features/   -> data/features             all feature months
    reference/  -> data/reference            company name map (keeps one spelling per company)
From the raw dataset (Uma0727/cfpb-complaints):
    complaints/year=<this year and last year>  -> data/parquet/complaints   (history of the months being re-cleaned)
    api_updates/updates.parquet                -> data/parquet/api_updates

Both datasets are public, so no token is needed (HF_TOKEN is used when it is set).
"""
import os
import shutil
from datetime import date
from pathlib import Path

from huggingface_hub import snapshot_download

RAW_REPO = os.environ.get("HF_REPO") or "Uma0727/cfpb-complaints"
PROCESSED_REPO = os.environ.get("HF_PROCESSED_REPO") or "Uma0727/cfpb-complaints-processed"
TOKEN = os.environ.get("HF_TOKEN") or None
STAGING = Path("data/_download")


def fetch_processed():
    snapshot_download(PROCESSED_REPO, repo_type="dataset", local_dir=str(STAGING), token=TOKEN,
                      allow_patterns=["clean/*.parquet", "features/*.parquet", "reference/*"])
    for src, dst in [("clean", "data/clean/complaints"), ("features", "data/features"), ("reference", "data/reference")]:
        s, d = STAGING / src, Path(dst)
        if not s.exists() or not any(s.iterdir()):
            raise SystemExit(f"Nothing found in {PROCESSED_REPO}/{src}. Upload the processed data first (upload_processed_data.py).")
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists():
            shutil.rmtree(d)
        shutil.move(str(s), str(d))        # move, not copy, so the runner disk holds the data once
    shutil.rmtree(STAGING, ignore_errors=True)


def fetch_raw():
    year = date.today().year
    patterns = [f"complaints/year={y}/*" for y in (year, year - 1)] + ["api_updates/*"]
    snapshot_download(RAW_REPO, repo_type="dataset", local_dir="data/parquet", token=TOKEN, allow_patterns=patterns)
    if not any(Path("data/parquet/complaints").rglob("*.parquet")):
        raise SystemExit(f"No history found in {RAW_REPO}.")
    if not Path("data/parquet/api_updates/updates.parquet").exists():
        raise SystemExit(f"No api_updates/updates.parquet found in {RAW_REPO}.")


if __name__ == "__main__":
    fetch_processed()
    print("Processed data downloaded:", {k: len(list(Path(p).glob('*.*'))) for k, p in
          [("clean", "data/clean/complaints"), ("features", "data/features"), ("reference", "data/reference")]})
    fetch_raw()
    print("Raw data downloaded.")
