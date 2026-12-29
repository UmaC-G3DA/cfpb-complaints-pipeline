"""Write status.json for the processed dataset and upload it to the root of the dataset on Hugging Face.

It shows, at a glance, how fresh the processed data is: newest complaint date, row counts, last run time.
Run as the last step of the processing workflow (after the upload of the data folders).

    python write_status.py            writes data/status.json and uploads it (needs HF_TOKEN)
    python write_status.py --no-upload   only writes the file
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb

HF_REPO = "Uma0727/cfpb-complaints-processed"
ap = argparse.ArgumentParser()
ap.add_argument("--no-upload", action="store_true")
args = ap.parse_args()

con = duckdb.connect()
clean = Path("data/clean/complaints/*.parquet").as_posix()
feat = Path("data/features/features_*.parquet").as_posix()
fact = Path("data/model/fact_complaints.parquet").as_posix()
rows, ids, first, newest = con.execute(
    f"SELECT COUNT(*), COUNT(DISTINCT complaint_id), MIN(date_received), MAX(date_received) FROM read_parquet('{clean}')").fetchone()
feature_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{feat}')").fetchone()[0]
fact_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{fact}')").fetchone()[0]
changed_file = Path("data/work/changed_months.json")
months = json.loads(changed_file.read_text()) if changed_file.exists() else []

status = {
    "last_run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "newest_complaint_date": str(newest),
    "oldest_complaint_date": str(first),
    "clean_rows": rows,
    "feature_rows": feature_rows,
    "fact_rows": fact_rows,
    "unique_complaint_ids": ids,
    "months_cleaned_in_this_run": months,
    "all_tables_match": rows == feature_rows == fact_rows == ids,
}
out = Path("data/status.json")
out.write_text(json.dumps(status, indent=2))
print(json.dumps(status, indent=2))
if not status["all_tables_match"]:
    sys.exit("STOP: clean, features and fact table do not have the same number of rows; status.json not uploaded")

if not args.no_upload:
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")
    HfApi(token=token).upload_file(path_or_fileobj=str(out), path_in_repo="status.json", repo_id=HF_REPO,
                                   repo_type="dataset", commit_message="Update status")
    print("status.json uploaded")
