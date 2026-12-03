# data/macro/build_macro_combined.py: builds macro_combined.csv, the file the observed-factor fits read: the three FRED series as quarterly
# means over the 48 quarters 2001Q1-2012Q4, side by side on `quarter` (1 = 2001Q1).
#
#   --from processed (default): join processed/quarterly_<name>.csv on `quarter`.
#   --from raw: first average raw/<name>.csv to calendar quarters, rounded to two decimals as
#     macroecon_data_process.reformat_csv() writes them, then join. This path groups by calendar
#     year and quarter rather than calling resample("QE"), which the pinned pandas 2.1.4 rejects.
#
# Output: --out PATH (default: macro_combined.csv next to this file). Written as the committed file is:
# a header row, no index, pandas' default float formatting.
import argparse
import os

import pandas as pd

SERIES = ["cpi_urban", "employment", "interest_rate"]
BASE = os.path.dirname(os.path.abspath(__file__))


def quarterly_from_raw(name):
    df = pd.read_csv(os.path.join(BASE, "raw", name + ".csv"), parse_dates=[0])
    date, value = df.columns[0], df.columns[1]
    q = df.groupby([df[date].dt.year, df[date].dt.quarter])[value].mean()
    q = q.reset_index(drop=True)
    q.index = range(1, len(q) + 1)
    # reformat_csv() writes with float_format="%.2f"; reproduce that rounding through the same text form
    vals = [float("%.2f" % v) for v in q.values]
    return pd.DataFrame({"quarter": q.index, "avg_" + name: vals})


def quarterly_from_processed(name):
    return pd.read_csv(os.path.join(BASE, "processed", "quarterly_" + name + ".csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="source", choices=["processed", "raw"], default="processed")
    ap.add_argument("--out", default=os.path.join(BASE, "macro_combined.csv"))
    a = ap.parse_args()
    load = quarterly_from_processed if a.source == "processed" else quarterly_from_raw
    combined = None
    for name in SERIES:
        df = load(name)
        combined = df if combined is None else combined.merge(df, on="quarter", how="inner")
    if len(combined) != 48:
        raise SystemExit(f"expected 48 quarters, got {len(combined)}")
    combined.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(combined)} quarters, from {a.source})")


if __name__ == "__main__":
    main()
