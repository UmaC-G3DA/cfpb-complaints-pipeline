"""Cleaning step of the FinVigilance pipeline (script version of 02_clean_complaints.ipynb).

    python clean_complaints.py --mode recent     months touched by the daily updates (daily run)
    python clean_complaints.py --mode all        every month (first time, or after a change in the cleaning rules)

Reads : data/parquet/complaints (history) and data/parquet/api_updates/updates.parquet
Writes: data/clean/complaints/complaints_YYYY-MM.parquet, data/reference/company_name_map.csv,
        data/work/changed_months.json (the months written by this run)
The run stops with an error (exit code 1) if the cleaned files fail the final checks,
so that nothing wrong is published.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd


def display(*args, **kwargs):      # the notebook shows tables here; the script only needs the numbers
    pass


ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["all", "recent"], required=True)
RUN_MODE = ap.parse_args().mode

HISTORY = "data/parquet/complaints/**/*.parquet"
UPDATES = Path("data/parquet/api_updates/updates.parquet")
OUT_DIR = Path("data/clean/complaints")

con = duckdb.connect()      # in-memory, only used to read the Parquet files fast

PLACEHOLDERS = ["none", "n/a", "na", "null", "nan", "unknown", "not reported", "not provided", ""]
STATE_CODES = set("""AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND
OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR VI GU AS MP UM PW MH FM AA AE AP""".split())

def read_month(start, end):
    """Complaints received from `start` (included) to `end` (excluded). Daily updates replace history rows."""
    hist = f"SELECT *, 0 AS priority FROM read_parquet('{HISTORY}', hive_partitioning=true) " \
           f"WHERE date_received >= DATE '{start}' AND date_received < DATE '{end}'"
    if UPDATES.exists():
        upd = f"SELECT *, 1 AS priority FROM read_parquet('{UPDATES.as_posix()}') " \
              f"WHERE CAST(date_received AS DATE) >= DATE '{start}' AND CAST(date_received AS DATE) < DATE '{end}'"
        both = f"{upd} UNION ALL BY NAME {hist}"
    else:
        both = hist
    sql = f"SELECT * EXCLUDE (priority, year) FROM ({both}) " \
          f"QUALIFY ROW_NUMBER() OVER (PARTITION BY complaint_id ORDER BY priority DESC) = 1"
    return con.execute(sql).df()

LABEL = {                       # the label written where a value is missing
    "product": "Not reported", "sub_product": "Not reported", "issue": "Not reported", "sub_issue": "Not reported",
    "company": "Not reported", "state": "Not reported", "zip_code": "Not reported",
    "submitted_via": "Not reported", "company_response_to_consumer": "Not reported",
    "company_public_response": "No public response", "timely_response": "Not reported", "tags": "No tag",
}
PRODUCT_GROUP = {               # the same product under its old and new CFPB name
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Credit card or prepaid card": "Credit card or prepaid card",
    "Credit card": "Credit card or prepaid card",
    "Prepaid card": "Credit card or prepaid card",
    "Payday loan, title loan, or personal loan": "Payday, title, personal or advance loan",
    "Payday loan, title loan, personal loan, or advance loan": "Payday, title, personal or advance loan",
}
COLUMN_ORDER = ["complaint_id", "date_received", "date_sent_to_company", "product", "product_group", "sub_product",
                "issue", "sub_issue", "company", "state", "zip_code", "submitted_via",
                "company_response_to_consumer", "company_public_response", "timely_response", "tags"]

MAP_FILE = Path("data/reference/company_name_map.csv")


def name_key(names):
    # capital letters, no punctuation, one space
    return (names.astype("string").str.upper().str.replace(r"[^A-Z0-9 ]", "", regex=True).str.split().str.join(" "))


union = f"SELECT company FROM read_parquet('{HISTORY}', hive_partitioning=true)"
if UPDATES.exists():
    union += f" UNION ALL SELECT company FROM read_parquet('{UPDATES.as_posix()}')"
names = con.execute(f"SELECT company, COUNT(*) AS n FROM ({union}) WHERE company IS NOT NULL GROUP BY 1").df()
names["company"] = names["company"].str.split().str.join(" ")                    # Rule 1 first (extra spaces)
names = names.groupby("company", as_index=False)["n"].sum()
names["name_key"] = name_key(names["company"])
names = names[names["name_key"].notna() & (names["name_key"] != "")]
best = names.sort_values("n", ascending=False).drop_duplicates("name_key")[["name_key", "company"]]

if MAP_FILE.exists() and RUN_MODE == "recent":
    saved = pd.read_csv(MAP_FILE, dtype=str, keep_default_na=False)
    new = best[~best["name_key"].isin(saved["name_key"])]
    name_map = pd.concat([saved, new], ignore_index=True)
else:
    name_map = best.copy()
MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
name_map.to_csv(MAP_FILE, index=False)
NAME_MAP = dict(zip(name_map["name_key"], name_map["company"]))

merged = names[names["company"] != names["name_key"].map(NAME_MAP)]
print("Company spellings in the data:", len(names), "| companies after merging:", len(name_map))
print("Spellings merged into another spelling:", len(merged), "| complaints affected:", int(merged["n"].sum()))
display(merged.assign(becomes=merged["name_key"].map(NAME_MAP))[["company", "n", "becomes"]].sort_values("n", ascending=False).head(10))

def clean(df):
    df = df.copy()
    notes = {}

    # 1-2. text columns: remove extra spaces, turn "None / N/A ..." into real missing values
    for c in LABEL:
        s = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        words = s.str.lower().isin([w for w in PLACEHOLDERS if w])
        notes.setdefault("placeholder_words", {})[c] = int(words.sum())
        df[c] = s.mask(s.str.lower().isin(PLACEHOLDERS))

    # 3. state
    s = df["state"].str.upper().replace({"UNITED STATES MINOR OUTLYING ISLANDS": "UM"})
    notes["invalid_state"] = int((s.notna() & ~s.isin(STATE_CODES)).sum())
    df["state"] = s.where(s.isin(STATE_CODES))

    # 4. ZIP
    z = df["zip_code"].str.upper()
    z5 = z.str.extract(r"^(\d{5})(?:-?\d{4})?$")[0]
    masked = z.where(z.str.match(r"^\d{3}XX$", na=False))
    zip_new = z5.fillna(masked)
    notes["invalid_zip"] = int((z.notna() & zip_new.isna()).sum())
    df["zip_code"] = zip_new

    # 5. timely_response must be Yes or No
    t = df["timely_response"].str.title()
    df["timely_response"] = t.where(t.isin(["Yes", "No"]))

    # 6. data types
    df["date_received"] = pd.to_datetime(df["date_received"])
    df["date_sent_to_company"] = pd.to_datetime(df["date_sent_to_company"], errors="coerce")
    df["complaint_id"] = pd.to_numeric(df["complaint_id"], errors="coerce").astype("Int64")

    # 7. product group
    df["product_group"] = df["product"].map(PRODUCT_GROUP).fillna(df["product"])

    # 8. duplicates
    before = len(df)
    df = df.drop_duplicates(subset="complaint_id", keep="last")
    notes["duplicates_removed"] = before - len(df)

    # 9. count the missing values BEFORE filling, then fill with labels
    true_missing = df[COLUMN_ORDER].isnull().sum()
    for c, label in LABEL.items():
        df[c] = df[c].fillna(label)
    df["product_group"] = df["product_group"].fillna(LABEL["product"])

    # 10. one spelling per company (name key -> most frequent spelling)
    standard = name_key(df["company"]).map(NAME_MAP)
    merged_rows = standard.notna() & (standard != df["company"])
    notes["company_names_merged"] = int(merged_rows.sum())
    df["company"] = standard.where(standard.notna(), df["company"])

    return df[COLUMN_ORDER], true_missing, notes

OUT_DIR.mkdir(parents=True, exist_ok=True)
lo, hi = con.execute(f"SELECT MIN(date_received), MAX(date_received) FROM read_parquet('{HISTORY}', hive_partitioning=true)").fetchone()
if UPDATES.exists():
    u_lo, u_hi = con.execute(f"SELECT MIN(CAST(date_received AS DATE)), MAX(CAST(date_received AS DATE)) FROM read_parquet('{UPDATES.as_posix()}')").fetchone()
    hi = max(hi, u_hi)
    if RUN_MODE == "recent":
        lo = u_lo                       # only the months the daily updates touch
elif RUN_MODE == "recent":
    raise SystemExit("No updates file found, nothing to do for RUN_MODE = 'recent'.")
months = pd.period_range(lo, hi, freq="M")
if RUN_MODE == "all":
    for old in OUT_DIR.glob("*.parquet"):
        old.unlink()
print(f"Cleaning {len(months)} month(s): {months[0]} to {months[-1]}")
written_months = []

total_rows = 0
total_read = 0
total_missing = pd.Series(0, index=COLUMN_ORDER, dtype="int64")
total_notes = {"invalid_state": 0, "invalid_zip": 0, "duplicates_removed": 0, "company_names_merged": 0}
total_words = {c: 0 for c in LABEL}
for m in months:
    start = str(m.start_time.date())
    end = str((m.end_time + pd.Timedelta(days=1)).date())
    month_df = read_month(start, end)
    if month_df.empty:
        continue
    total_read += len(month_df)
    cleaned, miss, n = clean(month_df)
    con.register("cleaned_month", cleaned)
    con.execute(f"COPY cleaned_month TO '{(OUT_DIR / f'complaints_{m}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    con.unregister("cleaned_month")
    total_rows += len(cleaned)
    written_months.append(str(m))
    total_missing += miss
    for k in total_notes:
        total_notes[k] += n[k]
    for c, v in n["placeholder_words"].items():
        total_words[c] += v
    print(f"{m}: {len(cleaned):>9,} rows cleaned")

print(f"\nTotal rows cleaned: {total_rows:,}")
print(f"Rows read: {total_read:,} | rows saved: {total_rows:,} | duplicates removed: {total_notes['duplicates_removed']:,} | "
      f"check: {'PASS' if total_read == total_rows + total_notes['duplicates_removed'] else 'FAIL'}")
print("Changes:", total_notes)
print("\n'None / N/A' words turned into missing values, per column:")
print({c: v for c, v in total_words.items() if v > 0} or "none found")
summary = pd.DataFrame({"missing": total_missing, "missing_%": (total_missing / total_rows * 100).round(2)})
print("\nMissing values before filling:")
display(summary[summary["missing"] > 0].sort_values("missing_%", ascending=False))
Path("docs").mkdir(exist_ok=True)
summary.to_csv(f"docs/cleaning_missing_summary_{RUN_MODE}.csv")
Path("data/work").mkdir(parents=True, exist_ok=True)
Path("data/work/changed_months.json").write_text(json.dumps(written_months))
if total_read != total_rows + total_notes["duplicates_removed"]:
    sys.exit("STOP: rows read do not match rows saved + duplicates removed")

# ---------------------------------------------------------------- final checks (nothing is published if one fails)
print("\nFinal checks on the cleaned files written in this run")
problems = []
NOT_EMPTY = list(LABEL) + ["product_group", "complaint_id", "date_received"]     # date_sent_to_company may be empty (not yet sent)
BAD_WORDS = ("none", "n/a", "na", "null", "nan", "unknown", "")     # "Not reported" is the label we write on purpose
for m in written_months:
    f = (OUT_DIR / f"complaints_{m}.parquet").as_posix()
    n_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{f}')").fetchone()[0]
    n_ids = con.execute(f"SELECT COUNT(DISTINCT complaint_id) FROM read_parquet('{f}')").fetchone()[0]
    if n_rows != n_ids:
        problems.append(f"{m}: duplicate Complaint IDs ({n_rows - n_ids})")
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall()]
    if cols != COLUMN_ORDER:
        problems.append(f"{m}: columns differ from the expected list")
        continue
    for col in NOT_EMPTY:
        nulls = con.execute(f'SELECT COUNT(*) FROM read_parquet(\'{f}\') WHERE "{col}" IS NULL').fetchone()[0]
        if nulls:
            problems.append(f"{m}: {col} has {nulls:,} empty values")
    for col in LABEL:
        bad = con.execute(f'SELECT COUNT(*) FROM read_parquet(\'{f}\') WHERE lower(trim("{col}")) IN {BAD_WORDS}').fetchone()[0]
        if bad:
            problems.append(f"{m}: {col} has {bad:,} placeholder words (None / N/A ...)")
    wrong = con.execute(f"SELECT COUNT(*) FROM read_parquet('{f}') WHERE timely_response NOT IN ('Yes', 'No', 'Not reported')").fetchone()[0]
    if wrong:
        problems.append(f"{m}: timely_response has {wrong:,} values other than Yes / No / Not reported")
    if n_rows == 0:
        problems.append(f"{m}: no rows")
if written_months:
    tags = con.execute(f"SELECT tags, COUNT(*) AS n FROM read_parquet('{(OUT_DIR / f'complaints_{written_months[-1]}.parquet').as_posix()}') GROUP BY 1 ORDER BY 2 DESC").df()
    print("Tag values in the newest month:", dict(zip(tags["tags"], tags["n"])))
if problems:
    print("FAILED:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print(f"PASS: {len(written_months)} month file(s) checked (no empty values, no placeholder words, no duplicate IDs)")
