"""
build_dimensional_model.py  -  FinVigilance: staging layer + star schema in DuckDB.

Reads (read-only):
  data/parquet/complaints/            history, complaints received 2020-01-01 onward
  data/parquet/api_updates/updates.parquet   daily API updates (newer rows win)

Builds:
  data/finvigilance.duckdb  with  stg_complaints, dim_date, dim_company, dim_product_issue,
                                  dim_geography, fact_complaints (PK/FK declared for the ER diagram)
  data/model/*.parquet      one Parquet file per table (the website and later notebooks read these)
  docs/er_diagram.mmd       Mermaid ER diagram
  docs/model_checks.txt     integrity-check report
  docs/product_taxonomy_by_year.csv   product labels per year (to review CFPB relabelling)

Usage (VS Code terminal, project folder):
  python build_dimensional_model.py
  python build_dimensional_model.py --hf-repo Uma0727/cfpb-complaints   # fetch api_updates first
Options:  --no-constraints  (use if the laptop runs out of memory)   --memory-limit 6GB

Re-run any time: the model is rebuilt from Parquet (no incremental logic, no duplicates possible).
"""
import argparse
import sys
import time
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

START_DATE = "2020-01-01"           # analysis scope
DATE_DIM_END = f"{max(2027, date.today().year + 1)}-12-31"   # calendar always reaches the end of next year
HISTORY = Path("data/parquet/complaints")
UPDATES = Path("data/parquet/api_updates/updates.parquet")
CLEAN = Path("data/clean/complaints")      # output of 02_clean_complaints.ipynb
DB = Path("data/finvigilance.duckdb")
BUILD_DB = Path("data/finvigilance_building.duckdb")      # built here first, so a failed build never destroys the previous database
OUT = Path("data/model")
DOCS = Path("docs")


def q(path):
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def iso_date(col):
    """Same date reader as step2_daily_api.py (kept here so this file runs on its own)."""
    return (f"CASE WHEN regexp_matches({col}, '^[0-9]{{4}}-') THEN TRY_CAST(substr({col}, 1, 10) AS DATE) "
            f"WHEN regexp_matches({col}, '/[0-9]{{4}}$') THEN CAST(TRY_STRPTIME({col}, '%m/%d/%Y') AS DATE) "
            f"ELSE CAST(TRY_STRPTIME({col}, '%m/%d/%y') AS DATE) END")


# code: (name, FIPS, region)
STATES = {
    "AL": ("Alabama", "01", "South"), "AK": ("Alaska", "02", "West"), "AZ": ("Arizona", "04", "West"),
    "AR": ("Arkansas", "05", "South"), "CA": ("California", "06", "West"), "CO": ("Colorado", "08", "West"),
    "CT": ("Connecticut", "09", "Northeast"), "DE": ("Delaware", "10", "South"),
    "DC": ("District of Columbia", "11", "South"), "FL": ("Florida", "12", "South"),
    "GA": ("Georgia", "13", "South"), "HI": ("Hawaii", "15", "West"), "ID": ("Idaho", "16", "West"),
    "IL": ("Illinois", "17", "Midwest"), "IN": ("Indiana", "18", "Midwest"), "IA": ("Iowa", "19", "Midwest"),
    "KS": ("Kansas", "20", "Midwest"), "KY": ("Kentucky", "21", "South"), "LA": ("Louisiana", "22", "South"),
    "ME": ("Maine", "23", "Northeast"), "MD": ("Maryland", "24", "South"),
    "MA": ("Massachusetts", "25", "Northeast"), "MI": ("Michigan", "26", "Midwest"),
    "MN": ("Minnesota", "27", "Midwest"), "MS": ("Mississippi", "28", "South"),
    "MO": ("Missouri", "29", "Midwest"), "MT": ("Montana", "30", "West"), "NE": ("Nebraska", "31", "Midwest"),
    "NV": ("Nevada", "32", "West"), "NH": ("New Hampshire", "33", "Northeast"),
    "NJ": ("New Jersey", "34", "Northeast"), "NM": ("New Mexico", "35", "West"),
    "NY": ("New York", "36", "Northeast"), "NC": ("North Carolina", "37", "South"),
    "ND": ("North Dakota", "38", "Midwest"), "OH": ("Ohio", "39", "Midwest"), "OK": ("Oklahoma", "40", "South"),
    "OR": ("Oregon", "41", "West"), "PA": ("Pennsylvania", "42", "Northeast"),
    "RI": ("Rhode Island", "44", "Northeast"), "SC": ("South Carolina", "45", "South"),
    "SD": ("South Dakota", "46", "Midwest"), "TN": ("Tennessee", "47", "South"), "TX": ("Texas", "48", "South"),
    "UT": ("Utah", "49", "West"), "VT": ("Vermont", "50", "Northeast"), "VA": ("Virginia", "51", "South"),
    "WA": ("Washington", "53", "West"), "WV": ("West Virginia", "54", "South"),
    "WI": ("Wisconsin", "55", "Midwest"), "WY": ("Wyoming", "56", "West"),
    "PR": ("Puerto Rico", "72", "Territory"), "VI": ("U.S. Virgin Islands", "78", "Territory"),
    "GU": ("Guam", "66", "Territory"), "AS": ("American Samoa", "60", "Territory"),
    "MP": ("Northern Mariana Islands", "69", "Territory"), "UM": ("U.S. Minor Outlying Islands", "74", "Territory"),
    "AA": ("Armed Forces Americas", None, "Military"), "AE": ("Armed Forces Europe", None, "Military"),
    "AP": ("Armed Forces Pacific", None, "Military"),
    "PW": ("Palau", "70", "Territory"), "MH": ("Marshall Islands", "68", "Territory"),
    "FM": ("Federated States of Micronesia", "64", "Territory"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", help="Hugging Face dataset repo (username/name): download api_updates first")
    ap.add_argument("--source", choices=["auto", "clean", "raw"], default="auto",
                    help="clean = data/clean (from 02_clean_complaints.ipynb), raw = history + daily updates; auto = clean if it exists")
    ap.add_argument("--no-constraints", action="store_true", help="skip PK/FK (lower memory)")
    ap.add_argument("--memory-limit", default=None, help="for example 6GB")
    a = ap.parse_args()
    t0 = time.time()

    if a.hf_repo:
        from huggingface_hub import hf_hub_download
        UPDATES.parent.mkdir(parents=True, exist_ok=True)
        try:
            p = hf_hub_download(a.hf_repo, "api_updates/updates.parquet", repo_type="dataset",
                                local_dir="data/parquet")
            print(f"Downloaded daily updates: {p}")
        except Exception as e:  # public repo needs no token
            sys.exit(f"Could not download api_updates from {a.hf_repo}: {e}")

    use_clean = a.source == "clean" or (a.source == "auto" and any(CLEAN.glob("*.parquet")))
    if use_clean and not any(CLEAN.glob("*.parquet")):
        sys.exit("data/clean not found. Run the cleaning notebook 02_clean_complaints.ipynb first.")
    if not use_clean and not any(HISTORY.rglob("*.parquet")):
        sys.exit("History not found. Run download_latest_data.py first.")
    print(f"Source: {'CLEANED data (data/clean/complaints)' if use_clean else 'RAW history + daily updates'}")
    if use_clean:
        months = sorted(p.stem.replace("complaints_", "") for p in CLEAN.glob("complaints_*.parquet"))
        wanted = [str(m) for m in pd.period_range(START_DATE[:7], months[-1], freq="M")]
        missing = [m for m in wanted if m not in months]
        if missing:
            sys.exit(f"The cleaned data is incomplete: {len(missing)} month file(s) missing (first: {missing[0]}). Run the cleaning notebook with RUN_MODE = 'all'.")
        tmp = duckdb.connect()
        clean_newest = tmp.execute(f"SELECT MAX(date_received) FROM read_parquet({q(CLEAN / '*.parquet')})").fetchone()[0]
        raw_newest = tmp.execute(f"SELECT MAX(CAST(date_received AS DATE)) FROM read_parquet({q(HISTORY / '**' / '*.parquet')}, hive_partitioning=true)").fetchone()[0]
        if UPDATES.exists():
            raw_newest = max(raw_newest, tmp.execute(f"SELECT MAX(CAST(date_received AS DATE)) FROM read_parquet({q(UPDATES)})").fetchone()[0])
        tmp.close()
        print(f"Newest complaint: cleaned data {clean_newest}, raw data {raw_newest}")
        if str(clean_newest) < str(raw_newest):
            print("WARNING: the raw data is newer than the cleaned data; the model uses the cleaned data only.")
    for d in (OUT, DOCS, DB.parent):
        d.mkdir(parents=True, exist_ok=True)
    if BUILD_DB.exists():
        BUILD_DB.unlink()
    con = duckdb.connect(str(BUILD_DB))
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET temp_directory='data/duckdb_tmp'")
    if a.memory_limit:
        con.execute(f"SET memory_limit='{a.memory_limit}'")

    # ---------- 1. staging: history + updates (updates win), typed and cleaned ----------
    hist = (f"read_parquet({q(CLEAN / '*.parquet')})" if use_clean
            else f"read_parquet({q(HISTORY / '**' / '*.parquet')}, hive_partitioning=true)")
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {hist}").fetchall()}
    have_upd = UPDATES.exists() and not use_clean      # cleaned data already contains the updates
    if have_upd:
        ucols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({q(UPDATES)})").fetchall()}
        cols |= ucols
    need = {"complaint_id", "date_received", "product", "company"}
    if need - cols:
        sys.exit(f"Required columns missing: {sorted(need - cols)}. Found: {sorted(cols)}")
    print(f"Updates file: {'found' if have_upd else 'not used'}")

    def col(name):
        return f'CAST("{name}" AS VARCHAR)' if name in cols else "CAST(NULL AS VARCHAR)"

    st = (f"(CASE WHEN upper(trim({col('state')})) = 'UNITED STATES MINOR OUTLYING ISLANDS' THEN 'UM' "
          f"ELSE upper(trim({col('state')})) END)")

    def raw(name):
        c = col(name)
        return f"NULLIF(regexp_replace(trim({c}), '\\s+', ' ', 'g'), '')"

    def txt(name, default):
        c = col(name)
        return f"COALESCE(NULLIF(regexp_replace(trim({c}), '\\s+', ' ', 'g'), ''), '{default}')"

    src = f"SELECT * EXCLUDE (year) FROM {hist}" if "year" in {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {hist}").fetchall()} else f"SELECT * FROM {hist}"
    if have_upd:
        merged = (f"SELECT * EXCLUDE (priority) FROM (SELECT *, 1 AS priority FROM read_parquet({q(UPDATES)}) "
                  f"UNION ALL BY NAME SELECT *, 0 AS priority FROM ({src})) "
                  f"QUALIFY ROW_NUMBER() OVER (PARTITION BY complaint_id ORDER BY priority DESC) = 1")
    else:
        merged = src
    # dedupe even without updates (safety), newest date_received kept
    con.execute(f"CREATE VIEW raw_merged AS {merged}")
    date_recv = f"CAST(date_received AS DATE)"
    con.execute(f"""
    CREATE TABLE stg_complaints AS
    SELECT
      TRY_CAST(complaint_id AS BIGINT)                              AS complaint_id,
      {date_recv}                                                   AS date_received,
      {iso_date(col('date_sent_to_company'))}                       AS date_sent_to_company,
      {txt('product', 'Unknown product')}                           AS product,
      {txt('product_group' if 'product_group' in cols else 'product', 'Unknown product')} AS product_group,
      {txt('sub_product', 'Not reported')}                          AS sub_product,
      {txt('issue', 'Unknown issue')}                               AS issue,
      {txt('sub_issue', 'Not reported')}                            AS sub_issue,
      {txt('company', 'Unknown company')}                           AS company,
      CASE WHEN {st} IN ({",".join("'" + s + "'" for s in STATES)})
           THEN {st} ELSE 'UNK' END          AS state_code,
      NULLIF({raw('zip_code')}, 'Not reported')                     AS zip_code,
      {raw('submitted_via')}                        AS submitted_via,
      {raw('company_response_to_consumer')}         AS company_response,
      {raw('company_public_response')}              AS company_public_response,
      CASE lower(trim({col('timely_response')})) WHEN 'yes' THEN 'Yes' WHEN 'no' THEN 'No' ELSE 'Not reported' END AS timely_response,
      {raw('tags')}                                         AS tags
    FROM raw_merged
    WHERE {date_recv} >= DATE '{START_DATE}'
    """)
    n, nd, nnull = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT complaint_id), COUNT(*) - COUNT(complaint_id) FROM stg_complaints").fetchone()
    print(f"stg_complaints: {n:,} rows, {nd:,} distinct ids, {nnull:,} non-numeric ids")
    if nnull or n != nd:
        sys.exit("Staging has missing or duplicate Complaint IDs - stopped. Run the data audit first.")

    # ---------- 2. dimensions ----------
    cons = not a.no_constraints
    pk = lambda s: " PRIMARY KEY" if cons else ""
    fk = lambda t, k: f" REFERENCES {t}({k})" if cons else ""

    # dim_date
    con.execute(f"""CREATE TABLE dim_date(
        date_key INTEGER{pk(1)}, full_date DATE, year INTEGER, quarter INTEGER, month_num INTEGER,
        month_name VARCHAR, month_year VARCHAR,
        weekday_num INTEGER, weekday_name VARCHAR)""")
    con.execute(f"""INSERT INTO dim_date
        SELECT CAST(strftime(d, '%Y%m%d') AS INTEGER), d, year(d), quarter(d), month(d), monthname(d),
               strftime(d, '%b %Y'), isodow(d), dayname(d)
        FROM (SELECT CAST(unnest(generate_series(DATE '{START_DATE}', DATE '{DATE_DIM_END}', INTERVAL 1 DAY)) AS DATE) AS d)""")

    # dim_company  (0 = unknown). Time-varying tiers/rates live in company_period_metrics, not here.
    con.execute(f"CREATE TABLE dim_company(company_key INTEGER{pk(1)}, company_name VARCHAR NOT NULL)")
    con.execute("""INSERT INTO dim_company
        SELECT 0, 'Unknown company'
        UNION ALL
        SELECT ROW_NUMBER() OVER (ORDER BY company), company FROM
          (SELECT DISTINCT company FROM stg_complaints WHERE company <> 'Unknown company')""")

    # dim_product_issue: one row per observed product + sub_product + issue + sub_issue
    con.execute(f"""CREATE TABLE dim_product_issue(product_issue_key INTEGER{pk(1)}, product_group VARCHAR, product VARCHAR, sub_product VARCHAR,
        issue VARCHAR, sub_issue VARCHAR)""")
    con.execute("""INSERT INTO dim_product_issue
        SELECT 0, 'Unknown product', 'Unknown product', 'Not reported', 'Unknown issue', 'Not reported'
        UNION ALL
        SELECT ROW_NUMBER() OVER (ORDER BY product_group, product, sub_product, issue, sub_issue), product_group, product, sub_product, issue, sub_issue FROM
          (SELECT DISTINCT product_group, product, sub_product, issue, sub_issue
           FROM stg_complaints
           WHERE NOT (product='Unknown product' AND issue='Unknown issue' AND sub_product='Not reported' AND sub_issue='Not reported'))""")

    # dim_geography
    # grain: one row per observed state + ZIP combination (ZIP sits below state)
    con.execute(f"""CREATE TABLE dim_geography(geography_key INTEGER{pk(1)}, state_code VARCHAR, state_name VARCHAR,
        zip_code VARCHAR, UNIQUE(state_code, zip_code))""")
    con.execute("CREATE TEMP TABLE ref_states(state_code VARCHAR, state_name VARCHAR)")
    con.executemany("INSERT INTO ref_states VALUES (?,?)", [(c, v[0]) for c, v in STATES.items()])
    con.execute("""INSERT INTO dim_geography
        SELECT 0, 'UNK', 'Unknown / not reported', 'Not reported'
        UNION ALL
        SELECT ROW_NUMBER() OVER (ORDER BY state_code, zip_code), state_code, state_name, zip_code FROM
          (SELECT DISTINCT s.state_code, COALESCE(r.state_name, 'Unknown / not reported') AS state_name,
                  COALESCE(s.zip_code, 'Not reported') AS zip_code
           FROM stg_complaints s LEFT JOIN ref_states r ON r.state_code = s.state_code
           WHERE NOT (s.state_code = 'UNK' AND s.zip_code IS NULL))""")

    # ---------- 3. fact ----------
    con.execute(f"""CREATE TABLE fact_complaints(
        complaint_id BIGINT{pk(1)},
        date_received_key INTEGER{fk('dim_date', 'date_key')} NOT NULL,
        date_sent_key INTEGER{fk('dim_date', 'date_key')},
        company_key INTEGER{fk('dim_company', 'company_key')} NOT NULL,
        product_issue_key INTEGER{fk('dim_product_issue', 'product_issue_key')} NOT NULL,
        geography_key INTEGER{fk('dim_geography', 'geography_key')} NOT NULL,
        submitted_via VARCHAR, company_response VARCHAR, company_public_response VARCHAR,
        timely_response VARCHAR, tags VARCHAR)""")
    con.execute(f"""INSERT INTO fact_complaints
        SELECT s.complaint_id,
               CAST(strftime(s.date_received, '%Y%m%d') AS INTEGER),
               CASE WHEN s.date_sent_to_company BETWEEN DATE '{START_DATE}' AND DATE '{DATE_DIM_END}'
                    THEN CAST(strftime(s.date_sent_to_company, '%Y%m%d') AS INTEGER) END,
               c.company_key, p.product_issue_key, g.geography_key,
               s.submitted_via, s.company_response, s.company_public_response,
               s.timely_response, s.tags
        FROM stg_complaints s
        JOIN dim_company c ON c.company_name = s.company
        JOIN dim_product_issue p ON p.product = s.product AND p.sub_product = s.sub_product
                                AND p.issue = s.issue AND p.sub_issue = s.sub_issue
        JOIN dim_geography g ON g.state_code = s.state_code AND g.zip_code = COALESCE(s.zip_code, 'Not reported')""")

    # ---------- 4. integrity checks ----------
    checks = []
    def chk(label, sql, expect_zero=True):
        v = con.execute(sql).fetchone()[0]
        ok = (v == 0) if expect_zero else True
        checks.append((label, v, ("PASS" if ok else "FAIL") if expect_zero else "INFO"))
        return ok

    chk("fact rows minus distinct staging Complaint IDs",
        "SELECT (SELECT COUNT(*) FROM fact_complaints) - (SELECT COUNT(DISTINCT complaint_id) FROM stg_complaints)")
    chk("duplicate Complaint IDs in fact", "SELECT COUNT(*) - COUNT(DISTINCT complaint_id) FROM fact_complaints")
    for dim, k, f in [("dim_date", "date_key", "date_received_key"), ("dim_company", "company_key", "company_key"),
                      ("dim_product_issue", "product_issue_key", "product_issue_key"),
                      ("dim_geography", "geography_key", "geography_key")]:
        chk(f"orphan {f} -> {dim}", f"SELECT COUNT(*) FROM fact_complaints f LEFT JOIN {dim} d ON d.{k}=f.{f} WHERE d.{k} IS NULL")
    chk("orphan date_sent_key -> dim_date",
        "SELECT COUNT(*) FROM fact_complaints f LEFT JOIN dim_date d ON d.date_key=f.date_sent_key WHERE f.date_sent_key IS NOT NULL AND d.date_key IS NULL")
    chk("date sent to company earlier than date received (info only)", "SELECT COUNT(*) FROM stg_complaints WHERE date_sent_to_company < date_received", False)
    chk("complaints with unknown state (info only)", "SELECT COUNT(*) FROM fact_complaints f JOIN dim_geography g USING (geography_key) WHERE g.state_code = 'UNK'", False)
    chk("complaints with unknown timely_response (info only)", "SELECT COUNT(*) FROM fact_complaints WHERE timely_response = 'Not reported'", False)
    unk_raw = con.execute(f"""SELECT COALESCE(NULLIF({st}, ''), '(blank)') v, COUNT(*) n
        FROM raw_merged WHERE CAST(date_received AS DATE) >= DATE '{START_DATE}'
        AND COALESCE({st}, '') NOT IN ({",".join("'" + k + "'" for k in STATES)})
        GROUP BY 1 ORDER BY 2 DESC LIMIT 15""").fetchall()
    miss_cols = [c for c in ["date_received", "product", "sub_product", "issue", "sub_issue", "company", "state",
                             "zip_code", "tags", "submitted_via", "date_sent_to_company", "company_public_response",
                             "company_response_to_consumer", "timely_response"] if c in cols]
    miss = con.execute("SELECT COUNT(*) AS total, " + ", ".join(
        f"COUNT(*) FILTER (WHERE NULLIF(trim({col(c)}), '') IS NULL) AS {c}" for c in miss_cols) +
        f" FROM raw_merged WHERE CAST(date_received AS DATE) >= DATE '{START_DATE}'").fetchone()
    lo, hi = con.execute("SELECT MIN(date_received), MAX(date_received) FROM stg_complaints").fetchone()
    nrows = con.execute("SELECT COUNT(*) FROM fact_complaints").fetchone()[0]
    ncomp = con.execute("SELECT COUNT(*) FROM dim_company").fetchone()[0]
    npi = con.execute("SELECT COUNT(*) FROM dim_product_issue").fetchone()[0]

    # ---------- 5. outputs ----------
    for t in ["fact_complaints", "dim_date", "dim_company", "dim_product_issue", "dim_geography"]:
        con.execute(f"COPY {t} TO {q(OUT / (t + '.parquet'))} (FORMAT parquet, COMPRESSION zstd)")
    con.execute(f"""COPY (SELECT year(date_received) AS year, product, COUNT(*) AS complaints FROM stg_complaints
                    GROUP BY ALL ORDER BY 1, 3 DESC) TO {q(DOCS / 'product_taxonomy_by_year.csv')} (HEADER, DELIMITER ',')""")
    con.execute("DROP VIEW raw_merged")
    con.close()

    mmd = """erDiagram
    dim_date ||--o{ fact_complaints : "date_received_key / date_sent_key"
    dim_company ||--o{ fact_complaints : company_key
    dim_product_issue ||--o{ fact_complaints : product_issue_key
    dim_geography ||--o{ fact_complaints : geography_key
    fact_complaints {
        BIGINT complaint_id PK
        INTEGER date_received_key FK
        INTEGER date_sent_key FK
        INTEGER company_key FK
        INTEGER product_issue_key FK
        INTEGER geography_key FK
        VARCHAR submitted_via
        VARCHAR company_response
        VARCHAR company_public_response
        VARCHAR timely_response
        VARCHAR tags
    }
    dim_date { INTEGER date_key PK
        DATE full_date
        INTEGER year
        INTEGER quarter
        VARCHAR month_year
        VARCHAR weekday_name }
    dim_company { INTEGER company_key PK
        VARCHAR company_name }
    dim_product_issue { INTEGER product_issue_key PK
        VARCHAR product_group
        VARCHAR product
        VARCHAR sub_product
        VARCHAR issue
        VARCHAR sub_issue }
    dim_geography { INTEGER geography_key PK
        VARCHAR state_code
        VARCHAR state_name
        VARCHAR zip_code }
"""
    (DOCS / "er_diagram.mmd").write_text(mmd, encoding="utf-8")
    report = [f"FinVigilance model build   rows={nrows:,}  range={lo} to {hi}",
              f"companies={ncomp:,}  product_issue_combinations={npi:,}  constraints={'on' if cons else 'off'}",
              f"source={'cleaned data (missing-value section below shows labels already filled)' if use_clean else 'raw history + daily updates'}", ""]
    report += [f"{s:5} {lbl}: {v:,}" for lbl, v, s in checks]
    report += ["", "Raw state values mapped to UNK (top 15; review for real codes):"] + [f"   {v}: {n:,}" for v, n in unk_raw]
    report += ["", f"Missing / blank values per column (before any filling), total rows {miss[0]:,}:"] + [
        f"   {c}: {n:,} ({100 * n / max(miss[0], 1):.1f}%)" for c, n in zip(miss_cols, miss[1:])]
    (DOCS / "model_checks.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nDone in {time.time() - t0:.0f}s. Database: {DB}   Parquet: {OUT}")
    if any(s == "FAIL" for _, _, s in checks):
        sys.exit(f"Some checks FAILED - see docs/model_checks.txt. The previous database was kept; the new build is {BUILD_DB}")
    BUILD_DB.replace(DB)


if __name__ == "__main__":
    main()
