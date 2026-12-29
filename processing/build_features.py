"""Feature and metric step of the FinVigilance pipeline (script version of 03_feature_engineering.ipynb).

    python build_features.py --mode recent     only the months written by clean_complaints.py (data/work/changed_months.json)
    python build_features.py --mode all        every month

Reads : data/clean/complaints
Writes: data/features/features_YYYY-MM.parquet and the company metrics in data/metrics
The run stops with an error (exit code 1) if a check fails.
"""
import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def display(*args, **kwargs):      # the notebook shows tables here; the script only needs the numbers
    pass


ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["all", "recent"], required=True)
RUN_MODE = ap.parse_args().mode

CLEAN_DIR = Path("data/clean/complaints")
OUT_DIR = Path("data/features")
METRICS_DIR = Path("data/metrics")
con = duckdb.connect()

DELAY_BINS = [-1, 0, 3, 7, 30, np.inf]
DELAY_LABELS = ["Same day", "1-3 days", "4-7 days", "8-30 days", "More than 30 days"]

def read_clean_month(month):
    return con.execute(f"SELECT * FROM read_parquet('{(CLEAN_DIR / f'complaints_{month}.parquet').as_posix()}')").df()

FEATURE_COLUMNS = ["complaint_id", "date_received", "year_month", "company", "product_group", "issue", "state",
                   "days_to_company", "delay_group", "sent_after_30_days",
                   "timely_known", "is_untimely", "is_in_progress", "is_closed",
                   "got_monetary_relief", "got_non_monetary_relief", "got_any_relief", "got_explanation",
                   "is_servicemember", "is_older_american", "is_credit_reporting"]


def add_features(df):
    out = df[["complaint_id", "date_received", "company", "product_group", "issue", "state"]].copy()
    out["year_month"] = df["date_received"].dt.to_period("M").astype("string")
    out["days_to_company"] = (df["date_sent_to_company"] - df["date_received"]).dt.days.astype("Int64")
    out["delay_group"] = pd.cut(out["days_to_company"].astype("float"), bins=DELAY_BINS, labels=DELAY_LABELS).astype("string").fillna("Unknown")
    out["sent_after_30_days"] = out["days_to_company"] > 30
    out["timely_known"] = df["timely_response"].isin(["Yes", "No"])
    out["is_untimely"] = df["timely_response"].eq("No")
    response = df["company_response_to_consumer"]
    out["is_in_progress"] = response.eq("In progress")
    out["is_closed"] = response.str.startswith("Closed")
    out["got_monetary_relief"] = response.eq("Closed with monetary relief")
    out["got_non_monetary_relief"] = response.eq("Closed with non-monetary relief")
    out["got_any_relief"] = out["got_monetary_relief"] | out["got_non_monetary_relief"]
    out["got_explanation"] = response.eq("Closed with explanation")
    out["is_servicemember"] = df["tags"].str.contains("Servicemember", na=False)
    out["is_older_american"] = df["tags"].str.contains("Older American", na=False)
    out["is_credit_reporting"] = df["product_group"].eq("Credit reporting")
    return out[FEATURE_COLUMNS]

OUT_DIR.mkdir(parents=True, exist_ok=True)
months = sorted(p.stem.replace("complaints_", "") for p in CLEAN_DIR.glob("complaints_*.parquet"))
if RUN_MODE == "all":
    for old in OUT_DIR.glob("*.parquet"):
        old.unlink()
todo = []
if RUN_MODE == "all":
    todo = list(months)
else:
    changed_file = Path("data/work/changed_months.json")
    if not changed_file.exists():
        sys.exit("data/work/changed_months.json not found: run clean_complaints.py first (or use --mode all)")
    changed = set(json.loads(changed_file.read_text()))
    for m in months:
        out_file = OUT_DIR / f"features_{m}.parquet"
        clean_file = CLEAN_DIR / f"complaints_{m}.parquet"
        if m in changed or not out_file.exists():
            todo.append(m)
        else:        # safety net: a month whose feature file has a different number of rows is rebuilt
            n_clean = con.execute(f"SELECT COUNT(*) FROM read_parquet('{clean_file.as_posix()}')").fetchone()[0]
            n_feat = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_file.as_posix()}')").fetchone()[0]
            if n_clean != n_feat:
                todo.append(m)
print(f"Creating features for {len(todo)} of {len(months)} month(s)")

total = 0
for m in todo:
    feat = add_features(read_clean_month(m))
    con.register("feat_month", feat)
    con.execute(f"COPY feat_month TO '{(OUT_DIR / f'features_{m}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    con.unregister("feat_month")
    total += len(feat)
    print(f"{m}: {len(feat):>9,} rows")
print(f"\nTotal rows created: {total:,}")

c_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{(CLEAN_DIR / '*.parquet').as_posix()}')").fetchone()[0]
f_rows, f_ids = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT complaint_id) FROM read_parquet('{(OUT_DIR / 'features_*.parquet').as_posix()}')").fetchone()
print(f"Cleaned rows: {c_rows:,}   Feature rows: {f_rows:,}   Distinct IDs: {f_ids:,}")
print("CHECK rows match:", "PASS" if c_rows == f_rows else "FAIL")
print("CHECK one row per Complaint ID:", "PASS" if f_rows == f_ids else "FAIL")
if c_rows != f_rows or f_rows != f_ids:
    sys.exit("STOP: feature files do not match the cleaned data")

TIER_LIMITS = [("Mega", 500_000), ("Major", 10_000), ("Mid-size", 1_000), ("Long-tail", 0)]
MIN_VELOCITY_VOLUME = 120
MIN_PEER_VOLUME = 100
MIN_PEER_GROUP = 5
MIN_INCREASE = 1_000

FEAT = (OUT_DIR / "features_*.parquet").as_posix()
METRICS_DIR.mkdir(parents=True, exist_ok=True)
con.execute(f"CREATE OR REPLACE VIEW f AS SELECT * FROM read_parquet('{FEAT}')")
max_date = pd.Timestamp(con.execute("SELECT MAX(date_received) FROM f").fetchone()[0])
last_month = max_date.to_period("M")
asof = last_month if max_date.normalize() == last_month.end_time.normalize() else last_month - 1
W = {"asof": str(asof), "lo12": str(asof - 11), "lo3": str(asof - 2), "p_lo": str(asof - 5), "p_hi": str(asof - 3)}
print(f"Newest complaint date: {max_date.date()}   As-of month (last completed): {W['asof']}")
print(f"Trailing 12 months: {W['lo12']} to {W['asof']}   Last 3 months: {W['lo3']} to {W['asof']}   Prior 3 months: {W['p_lo']} to {W['p_hi']}")


def save_parquet(table, name):
    con.register("tmp_table", table)
    con.execute(f"COPY tmp_table TO '{(METRICS_DIR / f'{name}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    con.unregister("tmp_table")


def pct(numerator, denominator):
    """Percentage; empty (NaN) when the denominator is 0."""
    return (100 * numerator / denominator.where(denominator > 0)).round(2)

company_month = con.execute("""
    SELECT company, year_month,
           COUNT(*)                                             AS complaints,
           SUM(timely_known::INT)                               AS timely_known,
           SUM(is_untimely::INT)                                AS timely_no,
           SUM(timely_known::INT) - SUM(is_untimely::INT)       AS timely_yes,
           SUM(is_closed::INT)                                  AS closed_known,
           SUM(got_monetary_relief::INT)                        AS monetary_relief,
           SUM(got_non_monetary_relief::INT)                    AS non_monetary_relief,
           SUM(got_explanation::INT)                            AS explanation,
           SUM(is_in_progress::INT)                             AS in_progress,
           SUM(is_servicemember::INT)                           AS servicemember,
           SUM(is_older_american::INT)                          AS older_american,
           SUM((is_servicemember AND is_older_american)::INT)   AS both_tags,
           SUM(sent_after_30_days::INT)                         AS sent_after_30_days
    FROM f GROUP BY company, year_month""").df()
save_parquet(company_month, "company_month")
print(company_month.shape)
company_month.sort_values(["year_month", "complaints"], ascending=[False, False]).head(8)

total_f = con.execute("SELECT COUNT(*) FROM f").fetchone()[0]
print(f"Feature rows: {total_f:,}   company_month total: {int(company_month['complaints'].sum()):,}   CHECK:",
      "PASS" if total_f == int(company_month["complaints"].sum()) else "FAIL")
if total_f != int(company_month["complaints"].sum()):
    sys.exit("STOP: company_month does not add up to the feature rows")

t12 = company_month[company_month["year_month"].between(W["lo12"], W["asof"])]
sc = t12.groupby("company").agg(
    complaints_12m=("complaints", "sum"), active_months_12m=("year_month", "nunique"),
    timely_known=("timely_known", "sum"), timely_yes=("timely_yes", "sum"),
    closed_known=("closed_known", "sum"), monetary_relief=("monetary_relief", "sum"),
    non_monetary_relief=("non_monetary_relief", "sum"), explanation=("explanation", "sum"),
    servicemember_12m=("servicemember", "sum"), older_american_12m=("older_american", "sum"), both_tags_12m=("both_tags", "sum"),
).reset_index()
print(sc.shape)
sc.head()

lows = [limit for name, limit in reversed(TIER_LIMITS)]            # [0, 1000, 10000, 500000]
names = [name for name, limit in reversed(TIER_LIMITS)]            # ["Long-tail", "Mid-size", "Major", "Mega"]
sc["volume_tier"] = pd.cut(sc["complaints_12m"], bins=lows + [np.inf], labels=names, right=False)
display(sc["volume_tier"].value_counts().reindex(names[::-1]))

sc["timely_rate_pct"] = pct(sc["timely_yes"], sc["timely_known"])
sc["timely_coverage_pct"] = pct(sc["timely_known"], sc["complaints_12m"])
sc[["company", "complaints_12m", "timely_known", "timely_yes", "timely_rate_pct", "timely_coverage_pct"]].sort_values("complaints_12m", ascending=False).head(5)

sc["monetary_relief_rate_pct"] = pct(sc["monetary_relief"], sc["closed_known"])
sc["non_monetary_relief_rate_pct"] = pct(sc["non_monetary_relief"], sc["closed_known"])
sc["explanation_share_pct"] = pct(sc["explanation"], sc["closed_known"])
sc["total_relief_rate_pct"] = pct(sc["monetary_relief"] + sc["non_monetary_relief"], sc["closed_known"])
sc["monetary_relief_share_of_all_pct"] = pct(sc["monetary_relief"], sc["complaints_12m"])
sc["outcome_coverage_pct"] = pct(sc["closed_known"], sc["complaints_12m"])
sc[["company", "closed_known", "monetary_relief_rate_pct", "non_monetary_relief_rate_pct",
    "explanation_share_pct", "total_relief_rate_pct", "outcome_coverage_pct"]].sort_values("closed_known", ascending=False).head(5)

last3 = company_month[company_month["year_month"].between(W["lo3"], W["asof"])].groupby("company")["complaints"].sum()
sc["complaints_3m"] = sc["company"].map(last3).fillna(0).astype(int)
sc["velocity_index"] = (sc["complaints_3m"] / (sc["complaints_12m"] / 12 * 3)).round(3)
sc["velocity_reliable"] = sc["complaints_12m"] >= MIN_VELOCITY_VOLUME
sc[["company", "complaints_12m", "complaints_3m", "velocity_index", "velocity_reliable"]].sort_values("complaints_12m", ascending=False).head(5)

company_product = con.execute(f"""
    SELECT company, product_group, COUNT(*) AS n FROM f
    WHERE year_month BETWEEN '{W["lo12"]}' AND '{W["asof"]}' GROUP BY company, product_group""").df()
top_product = (company_product.sort_values(["company", "n", "product_group"], ascending=[True, False, True])
               .drop_duplicates("company").rename(columns={"product_group": "primary_product", "n": "primary_product_complaints"}))
sc = sc.merge(top_product, on="company", how="left")
sc["primary_product_share_pct"] = pct(sc["primary_product_complaints"], sc["complaints_12m"]).round(1)
sc[["company", "complaints_12m", "primary_product", "primary_product_share_pct"]].sort_values("complaints_12m", ascending=False).head(5)

tier = sc.groupby("volume_tier", observed=True)[["timely_yes", "timely_known", "monetary_relief", "non_monetary_relief", "closed_known"]].sum()
sc["tier_timely_rate_pct"] = sc["volume_tier"].map(pct(tier["timely_yes"], tier["timely_known"]))
sc["tier_total_relief_rate_pct"] = sc["volume_tier"].map(pct(tier["monetary_relief"] + tier["non_monetary_relief"], tier["closed_known"]))

def peer_percentile(qualifies, metric):
    sub = sc[qualifies].copy()
    sub["size"] = sub.groupby("volume_tier", observed=True)["company"].transform("count")
    sub["percentile"] = sub.groupby("volume_tier", observed=True)[metric].rank(pct=True).round(3)
    sub.loc[sub["size"] < MIN_PEER_GROUP, "percentile"] = np.nan
    return sub["size"], sub["percentile"]

sc["peer_group_size_timely"], sc["timely_rate_peer_percentile"] = peer_percentile(sc["timely_known"] >= MIN_PEER_VOLUME, "timely_rate_pct")
sc["peer_group_size_relief"], sc["relief_rate_peer_percentile"] = peer_percentile(sc["closed_known"] >= MIN_PEER_VOLUME, "total_relief_rate_pct")
sc.sort_values("complaints_12m", ascending=False)[["company", "volume_tier", "total_relief_rate_pct", "tier_total_relief_rate_pct", "peer_group_size_relief", "relief_rate_peer_percentile"]].head(8)

sc = sc.sort_values("complaints_12m", ascending=False).reset_index(drop=True)
company_scorecard = sc
save_parquet(company_scorecard, "company_scorecard")
print(company_scorecard.shape)
company_scorecard.head(10).T

intake_lag_summary = con.execute("""
    SELECT product_group, year_month, COUNT(*) AS complaints,
           SUM((days_to_company IS NOT NULL)::INT) AS lag_known,
               SUM((days_to_company IS NULL)::INT) AS lag_missing,
           SUM((days_to_company < 0)::INT)     AS lag_negative,
           ROUND(AVG(days_to_company), 2)      AS lag_avg_days,
           MEDIAN(days_to_company)             AS lag_median_days,
           ROUND(QUANTILE_CONT(days_to_company, 0.9), 1) AS lag_p90_days,
           MAX(days_to_company)                AS lag_max_days,
           SUM(sent_after_30_days::INT)        AS sent_after_30_days
    FROM f GROUP BY product_group, year_month ORDER BY product_group, year_month""").df()
save_parquet(intake_lag_summary, "intake_lag_summary")
print("Missing lag:", int(intake_lag_summary["lag_missing"].sum()), "| Negative lag:", int(intake_lag_summary["lag_negative"].sum()))
display(intake_lag_summary.tail(6))

parts = []
for dim, expr in [("product_issue", "product_group || ' | ' || issue"), ("state", "state")]:
    parts.append(f"""
        SELECT '{dim}' AS dimension, {expr} AS name,
               SUM((year_month BETWEEN '{W["p_lo"]}' AND '{W["p_hi"]}')::INT) AS prior_3m,
               SUM((year_month BETWEEN '{W["lo3"]}' AND '{W["asof"]}')::INT)  AS last_3m
        FROM f WHERE year_month BETWEEN '{W["p_lo"]}' AND '{W["asof"]}' GROUP BY 1, 2""")
change_contribution = con.execute(" UNION ALL ".join(parts)).df()
change_contribution["change"] = change_contribution["last_3m"] - change_contribution["prior_3m"]
change_contribution["total_change"] = change_contribution.groupby("dimension")["change"].transform("sum")
change_contribution["share_of_increase_pct"] = (100 * change_contribution["change"] / change_contribution["total_change"]).round(2)
change_contribution.loc[change_contribution["total_change"] < MIN_INCREASE, "share_of_increase_pct"] = np.nan
change_contribution = change_contribution.sort_values(["dimension", "change"], ascending=[True, False]).reset_index(drop=True)
save_parquet(change_contribution, "change_contribution")
for dim in ["product_issue", "state"]:
    part = change_contribution[change_contribution["dimension"] == dim]
    print(f"{dim}: total change {int(part['total_change'].iloc[0]):,}")
    display(part.head(5)[["name", "prior_3m", "last_3m", "change", "share_of_increase_pct"]])

for t in ["company_month", "company_scorecard", "intake_lag_summary", "change_contribution"]:
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{(METRICS_DIR / (t + '.parquet')).as_posix()}')").fetchone()[0]
    print(f"{t:22} {n:>10,} rows  -> {METRICS_DIR / (t + '.parquet')}")

top5 = company_scorecard.head(5)
names = "', '".join(n.replace("'", "''") for n in top5["company"])
direct = con.execute(f"""
    SELECT company, COUNT(*) AS complaints_12m,
           ROUND(100.0 * SUM((timely_known AND NOT is_untimely)::INT) / NULLIF(SUM(timely_known::INT), 0), 2) AS timely_rate_pct,
           ROUND(100.0 * SUM(got_any_relief::INT) / NULLIF(SUM(is_closed::INT), 0), 2) AS total_relief_rate_pct,
           ROUND(SUM((year_month BETWEEN '{W["lo3"]}' AND '{W["asof"]}')::INT) / (COUNT(*) / 12.0 * 3), 3) AS velocity_index
    FROM f WHERE year_month BETWEEN '{W["lo12"]}' AND '{W["asof"]}' AND company IN ('{names}')
    GROUP BY company""").df()
both = top5.merge(direct, on="company", suffixes=("_scorecard", "_sql"))
for m in ["complaints_12m", "timely_rate_pct", "total_relief_rate_pct", "velocity_index"]:
    both[m + "_diff"] = (both[m + "_scorecard"].astype(float) - both[m + "_sql"].astype(float)).abs()
diff_cols = [c for c in both.columns if c.endswith("_diff")]
display(both[["company"] + diff_cols])
ok_scorecard = (both[diff_cols].fillna(0) <= 0.01).all().all()
print("CHECK scorecard = independent SQL result:", "PASS" if ok_scorecard else "FAIL")
if not ok_scorecard:
    sys.exit("STOP: scorecard differs from the independent SQL result")
