# CFPB Complaints Pipeline

An automated, fail-safe data pipeline that keeps a 2020-to-date copy of the U.S. CFPB Consumer Complaint Database current every day. It pulls new and changed complaints from the official CFPB API, merges them into a permanent history without duplicates, and publishes the result as a public Hugging Face dataset that feeds analysis and a live dashboard.

Part of Data Analytics capstone on early warning and forecasting for consumer financial complaints.

Problem it solves:

Complaint data changes after it is first published: complaints appear days late, and company responses are updated. A one-off download goes stale and a naive daily append creates duplicates. This pipeline is built to be idempotent: run it once or ten times a day and the result is the same.

# Data

Source: CFPB Consumer Complaint Database, all financial products, received 2020-01-01 to present

Size: about 18.2 million complaints at first load (December 2026)

Dataset: https://huggingface.co/datasets/Uma0727/cfpb-complaints

Full field description and read example: see the dataset card

# How the daily update works

1. Lookback window:  Each daily run re-pulls the last 30 days (60 days on Sundays) up to today. This is how far back it looks, not how often it runs. The extended window helps capture late-published complaints and changes to existing complaint statuses. CFPB publishes a complaint after the company responds or after 15 days, so recent days fill in late and responses can change. 

2. Merge by complaint_id: One row per complaint. If the ID already exists, the newest row replaces the old one (this is how updated company responses are captured); new IDs are added. No duplicates.

3. Separate storage: Historical Parquet files are never rewritten. Daily rows go to api_updates/updates.parquet; analysis reads both through one combined view.

4. Fail-safe: On any download or validation failure the job stops before uploading, so published data is never left half-updated.

5. Freshness marker: Each successful run writes status.json (last_run_utc, latest_complaint_date, api_update_rows, lookback_days) for the dashboard's "Last updated" label.

# Repository contents

File	Purpose
.github/workflows/daily_update.yml	Daily schedule and manual trigger

hf_daily_update.py	Orchestrator: download from Hugging Face, run the update, upload results

step2_daily_api.py	API pull with browser-style headers, lookback, merge by ID, combined view; falls back to CFPB's full official file if the API is refused

requirements.txt	duckdb, huggingface_hub

One-time local setup (not run by the scheduler): convert the downloaded CFPB zip files to year-partitioned Parquet, then upload them to Hugging Face. Adding those two scripts under scripts/ makes the project fully reproducible (do not commit any data files).

# Setup
Create a public Hugging Face dataset and upload the history (complaints/year=YYYY/).

In this repository open Settings, Secrets and variables, Actions:

Secret HF_TOKEN: a Hugging Face token with write access to the dataset

Variable HF_REPO: YOUR_HF_USERNAME/cfpb-complaints

Run Actions, Daily CFPB update, Run workflow once to verify; afterwards it runs on schedule.

Never commit tokens or keys. Secrets live only in GitHub Actions secrets.

# Data quality checks
Duplicate complaint_id after merge must be 0 (verified at base load and on every run)

Rows with unreadable dates or missing IDs stop the run before any upload

Required columns are validated; unexpected API column changes stop the run

Base load: 0 duplicate IDs, 0 unreadable dates; narrative-to-complaint ID match 99.2 percent

## Processed Data Workflow

A second workflow, **Process CFPB data** (`.github/workflows/process_data.yml`), keeps the cleaned and analytical data up to date. It starts automatically when the **Daily CFPB update** workflow finishes successfully, and it can also be started manually from the Actions tab.

**Steps of each run**

1. Download the raw history, the API updates and the existing processed data from Hugging Face.
2. Clean the recently changed months (one row per Complaint ID, standardised company names and labelled missing values).
3. Rebuild the analytical features and company metrics for the changed months.
4. Rebuild the DuckDB star schema (fact table and dimensions).
5. Upload the cleaned data, features, metrics and model tables to the processed dataset.
6. Write `status.json` with the run time, the newest complaint date and the row counts.

If a step fails, the run stops before anything is uploaded, so the published data stays consistent. Runs are re-runnable: processing the same data twice gives the same result.

**Scripts** (`processing/` folder)

| File | Purpose |
|---|---|
| `download_inputs.py` | Downloads the required raw and processed files from Hugging Face. |
| `clean_complaints.py` | Cleans the complaint records and writes monthly Parquet files. |
| `build_features.py` | Creates analytical features and company metric tables. |
| `build_dimensional_model.py` | Builds the DuckDB star schema. |
| `upload_processed_data.py` | Publishes the processed tables to Hugging Face. |
| `write_status.py` | Writes `status.json` with run details and row counts. |

**Processed dataset:** [Uma0727/cfpb-complaints-processed](https://huggingface.co/datasets/Uma0727/cfpb-complaints-processed)

# Known limitations
Provisional recent data: The latest ~2 weeks are incomplete and rise as CFPB publishes. Dashboards should label them provisional.

Late changes: Changes to complaints older than 15 days are not caught by the daily run; a periodic full refresh from CFPB's official file corrects them.

Narratives: CFPB stopped publishing complaint narratives on 14 August 2026. Text analysis therefore uses a frozen historical archive (January to August 2026), is not refreshed daily, and the narrative file is not stored in this repository.

Scheduling: GitHub scheduled runs can start late, and in public repositories they are disabled after 60 days without repository activity; check the Actions tab periodically.

Storage: Hugging Face free public storage is best-effort; keep a local backup of the base load.
Not representative. Complaints are unverified and not a statistical sample of consumer experience.

# Roadmap
Data cleaning, EDA, handling missing-values, feature engineering and analysis

Anomaly detection and forecasting of complaint volumes by product and company

Daily summary files for the website, with a "Last updated" indicator

Interactive dashboard with insights linking data to decisions

# Source and disclaimer

Data: U.S. Consumer Financial Protection Bureau, Consumer Complaint Database (https://www.consumerfinance.gov/data-research/consumer-complaints/; API docs https://cfpb.github.io/api/ccdb/). This is an independent academic project, not affiliated with or endorsed by the CFPB.
