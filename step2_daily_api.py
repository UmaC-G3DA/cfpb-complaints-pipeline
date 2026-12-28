"""Step 2: daily pull of CFPB complaints through the API and merge by complaint_id.

LOGIC
- Run this script ONCE EVERY DAY.
- - Each run uses a LOOKBACK WINDOW: it re-checks the 30 days before the latest saved
  date (60 days on Sundays), up to today. This is how far back it looks, NOT how often it runs.
  Reason: complaints can be published late and company responses can change.
- One row per complaint_id. The newest downloaded row replaces the old one,
  so running twice never creates duplicates.
- History from step 1 is never modified. API rows are kept in a separate file.
- If any download fails, nothing is saved and the previous data stays as it was.
- API = the official CFPB Consumer Complaint Database search API
  (cfpb.github.io/api/ccdb/api.html). It is sent browser-like headers, because the
  server answers 403 to bare script requests.
- If the API still refuses (HTTP 403/406), the script automatically falls back to
  CFPB's official full file (files.consumerfinance.gov/ccdb/complaints.csv.zip) and
  keeps only the same lookback window. The merge logic is identical.

Usage (same folder as step1_load_history.py):
  python step2_daily_api.py --test   (download one day only, save nothing)
  python step2_daily_api.py          (the real daily run)
"""
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import duckdb

API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
LOOKBACK_DAYS =  60 if date.today().weekday() == 6 else 30
ZIP_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "text/csv,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.consumerfinance.gov/data-research/consumer-complaints/search/",
}


class ApiBlocked(Exception):
    """The API refused the request (403/406), so the zip fallback is used."""
BASE = Path(__file__).resolve().parent / "data"
HISTORY = BASE / "parquet" / "complaints"
UPDATES = BASE / "parquet" / "api_updates" / "updates.parquet"


def q(path):
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def snake(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def iso_date(col):
    """SQL that reads 2026-12-07, 2026-12-07T.., 12/07/2026 or 12/07/26 as a DATE."""
    return (f"CASE WHEN regexp_matches({col}, '^[0-9]{{4}}-') THEN TRY_CAST(substr({col}, 1, 10) AS DATE) "
            f"WHEN regexp_matches({col}, '/[0-9]{{4}}$') THEN CAST(TRY_STRPTIME({col}, '%m/%d/%Y') AS DATE) "
            f"ELSE CAST(TRY_STRPTIME({col}, '%m/%d/%y') AS DATE) END")


def download_day(day, folder):
    """Save all complaints received on one day as CSV. Retries 3 times."""
    params = urllib.parse.urlencode({
        "date_received_min": day.isoformat(),
        "date_received_max": (day + timedelta(days=1)).isoformat(),
        "format": "csv",
        "no_aggs": "true",
    })
    request = urllib.request.Request(f"{API}?{params}", headers=HEADERS)
    target = Path(folder) / f"{day.isoformat()}.csv"
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=600) as response, open(target, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            with open(target, "rb") as f:
                header = f.readline().decode("utf-8-sig", "replace")
            if "complaint_id" not in [snake(h) for h in header.split(",")]:
                raise ValueError(f"response is not the expected CSV: {header[:150]!r}")
            return target
        except urllib.error.HTTPError as error:
            if error.code in (403, 406):
                raise ApiBlocked(f"API answered HTTP {error.code}")
            print(f"  {day}: attempt {attempt} failed: {error}")
            time.sleep(10 * attempt)
        except Exception as error:
            print(f"  {day}: attempt {attempt} failed: {error}")
            time.sleep(10 * attempt)
    raise SystemExit("Download failed. Nothing was changed; run again later.")


def download_zip(folder):
    """Fallback: official full file from CFPB's file server, extracted to a temp folder."""
    print(f"Using fallback: downloading {ZIP_URL} (large file, please wait)")
    zip_path = Path(folder) / "complaints.csv.zip"
    request = urllib.request.Request(ZIP_URL, headers=HEADERS)
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=1800) as response, open(zip_path, "wb") as out:
                while chunk := response.read(1 << 22):
                    out.write(chunk)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(Path(folder) / "zip")
            zip_path.unlink()
            files = sorted((Path(folder) / "zip").rglob("*.csv"))
            if files:
                return files
            raise ValueError("no CSV inside the zip")
        except Exception as error:
            print(f"  zip attempt {attempt} failed: {error}")
            time.sleep(15 * attempt)
    raise SystemExit("Both API and zip download failed. Nothing was changed; run again later.")


def read_downloads(con, files, start):
    """Load downloaded CSV files into table 'fresh' with the same column names as history."""
    source = (f"read_csv([{', '.join(q(f) for f in files)}], header=true, all_varchar=true, "
              "delim=',', quote='\"', escape='\"', union_by_name=true)")
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    names = {snake(c): c for c in cols}
    missing = {"complaint_id", "date_received", "product", "company"} - set(names)
    if missing:
        raise SystemExit(f"API columns changed, missing {missing}. Found: {list(names)}")
    select = ", ".join(f'"{orig}" AS {new}' for new, orig in names.items())
    replace = [f"{iso_date('date_received')} AS date_received"]
    if "date_sent_to_company" in names:
        replace.append(f"CAST({iso_date('date_sent_to_company')} AS VARCHAR) AS date_sent_to_company")
    con.execute(f"CREATE TABLE fresh AS SELECT * FROM (SELECT * REPLACE ({', '.join(replace)}) "
                f"FROM (SELECT {select} FROM {source})) "
                f"WHERE date_received IS NULL OR date_received >= DATE '{start}'")
    bad = con.execute("SELECT COUNT(*) FROM fresh WHERE date_received IS NULL OR complaint_id IS NULL").fetchone()[0]
    if bad:
        raise SystemExit(f"{bad:,} rows have an unreadable date or ID. Nothing was changed.")
    return list(names)


def history_sql(con):
    source = f"read_parquet({q(HISTORY / '**' / '*.parquet')}, hive_partitioning=true)"
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    fix = ""
    if "date_sent_to_company" in cols:
        fix = f" REPLACE (CAST({iso_date('date_sent_to_company')} AS VARCHAR) AS date_sent_to_company)"
    return f"SELECT * EXCLUDE (year){fix} FROM {source}", cols


def main(test=False):
    if not any(HISTORY.rglob("*.parquet")):
        raise SystemExit("History not found. Run step1_load_history.py first.")
    con = duckdb.connect()
    history, history_cols = history_sql(con)
    last = con.execute(f"SELECT MAX(date_received) FROM ({history})").fetchone()[0]
    if UPDATES.exists():
        newer = con.execute(f"SELECT MAX(date_received) FROM read_parquet({q(UPDATES)})").fetchone()[0]
        last = max(last, newer)

    start, end = last - timedelta(days=LOOKBACK_DAYS), date.today()
    if test:
        start = end = last - timedelta(days=3)
    print(f"Latest saved date: {last}. Downloading {start} to {end}")

    with tempfile.TemporaryDirectory() as folder:
        files = []
        try:
            for i in range((end - start).days + 1):
                day = start + timedelta(days=i)
                files.append(download_day(day, folder))
                print(f"  {day}: downloaded {files[-1].stat().st_size / 1e6:.1f} MB")
        except ApiBlocked as error:
            print(f"{error}. Switching to the full-file fallback.")
            files = download_zip(folder)
        api_cols = read_downloads(con, files, start)

    rows, first, newest = con.execute(
        "SELECT COUNT(*), MIN(date_received), MAX(date_received) FROM fresh").fetchone()
    print(f"API rows: {rows:,}  range={first} to {newest}")
    absent = sorted(set(history_cols) - set(api_cols) - {"year"})
    print(f"History columns not returned by API: {absent or 'none'}")
    if test:
        print(f"API columns: {api_cols}\nTEST ONLY: nothing was saved.")
        return
    if rows == 0:
        raise SystemExit("API returned no rows for the whole window. Nothing was changed.")

    old = f"UNION ALL BY NAME SELECT *, 0 AS priority FROM read_parquet({q(UPDATES)})" if UPDATES.exists() else ""
    con.execute(f"""
        CREATE TABLE merged AS
        SELECT * EXCLUDE (priority) FROM (SELECT *, 1 AS priority FROM fresh {old})
        QUALIFY ROW_NUMBER() OVER (PARTITION BY complaint_id ORDER BY priority DESC) = 1
    """)
    UPDATES.parent.mkdir(parents=True, exist_ok=True)
    temp = UPDATES.with_suffix(".tmp")
    con.execute(f"COPY merged TO {q(temp)} (FORMAT parquet, COMPRESSION zstd)")
    os.replace(temp, UPDATES)  # swap only after the new file is fully written
    con.close()

    # One combined view for all analysis: SELECT * FROM complaints_all
    db = duckdb.connect(str(BASE / "cfpb.duckdb"))
    history, _ = history_sql(db)
    db.execute(f"""
        CREATE OR REPLACE VIEW complaints_all AS
        SELECT * FROM read_parquet({q(UPDATES)})
        UNION ALL BY NAME
        SELECT * FROM ({history}) h
        WHERE NOT EXISTS (SELECT 1 FROM read_parquet({q(UPDATES)}) u WHERE u.complaint_id = h.complaint_id)
    """)
    total, ids, newest = db.execute(
        "SELECT COUNT(*), COUNT(DISTINCT complaint_id), MAX(date_received) FROM complaints_all").fetchone()
    db.close()
    print(f"Combined data: rows={total:,}  duplicate_ids={total - ids:,}  latest_date={newest}")


if __name__ == "__main__":
    main(test="--test" in sys.argv)
