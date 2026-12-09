"""Step 3b-2: daily job run by GitHub Actions.

1. Download from Hugging Face: the latest two years of history + the saved API updates.
2. Run step2_daily_api.py logic: pull the LAST 15 DAYS from the CFPB API (15-day lookback
   window, run daily) and merge by complaint_id (newest row wins, no duplicates).
3. Upload the updated api_updates file + status.json back to Hugging Face.
If anything fails, the script stops BEFORE uploading, so the stored data stays as it was.

Needs environment variables: HF_TOKEN (secret) and HF_REPO (e.g. username/cfpb-complaints).
"""
import json
import os
from datetime import date, datetime, timezone

import duckdb
from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

import step2_daily_api as step2

REPO, TOKEN = os.environ["HF_REPO"], os.environ["HF_TOKEN"]
PARQUET = step2.BASE / "parquet"


def main():
    this_year = date.today().year
    patterns = [f"complaints/year={y}/*" for y in (this_year, this_year - 1)] + ["api_updates/*"]
    snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=str(PARQUET),
                      allow_patterns=patterns, token=TOKEN)
    if not any((PARQUET / "complaints").rglob("*.parquet")):
        raise SystemExit("No history found on Hugging Face. Run upload_history_to_hf.py first.")

    step2.main()  # exits with an error (nothing uploaded) if the download or checks fail

    updates = step2.UPDATES
    rows, newest = duckdb.connect().execute(
        f"SELECT COUNT(*), MAX(date_received) FROM read_parquet({step2.q(updates)})").fetchone()
    status = step2.BASE / "status.json"
    status.write_text(json.dumps({
        "last_run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latest_complaint_date": str(newest),
        "api_update_rows": rows,
        "lookback_days": step2.LOOKBACK_DAYS,
    }, indent=2))

    HfApi(token=TOKEN).create_commit(
        repo_id=REPO, repo_type="dataset",
        operations=[CommitOperationAdd("api_updates/updates.parquet", str(updates)),
                    CommitOperationAdd("status.json", str(status))],
        commit_message=f"Daily update {date.today()}")
    print("Uploaded updates and status to Hugging Face.")


if __name__ == "__main__":
    main()
