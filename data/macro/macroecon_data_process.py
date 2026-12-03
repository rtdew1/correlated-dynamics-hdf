# data/macro/macroecon_data_process.py: reformat_csv() averages a monthly FRED series in raw/ to quarters
#   and writes processed/quarterly_<name>.csv (paths are relative to this file). build_macro_combined.py
#   joins the three processed files into macro_combined.csv, the file the observed-factor fits read.
#   Run: python -c "from macroecon_data_process import reformat_csv; reformat_csv('employment.csv')" from data/macro/
import os
import pandas as pd

#reformat raw macroecon data
def reformat_csv(filename):
    #set directories
    base_dir = os.path.dirname(__file__)
    processed_dir = os.path.join(base_dir, "processed")
    csv_path = os.path.join(base_dir, "raw", filename)
    df = pd.read_csv(csv_path, parse_dates = [0])
    df = df.set_index(df.columns[0])

    #change to quarter results ("QE", the quarter-end alias of pandas 2.2 and later, is "Q" in the
    #package's pinned pandas 2.1.4)
    try:
        quarterly = df.resample("QE").mean()
    except ValueError:
        quarterly = df.resample("Q").mean()

    #replace date index with quarter numbers
    quarterly.reset_index(drop = True, inplace = True)
    quarterly.index = range(1, len(quarterly) + 1)
    quarterly.index.name = "quarter"

    #rename columns and save
    output_path = os.path.join(processed_dir, "quarterly_" + filename)
    quarterly.rename(columns = {df.columns[0]: "avg_" + os.path.splitext(filename)[0]}, 
                     inplace = True)
    quarterly.to_csv(output_path, float_format = "%.2f")


if __name__ == "__main__":
    # Running this file does nothing; call reformat_csv() on each raw series to rebuild processed/:
    # reformat_csv("cpi_urban.csv")
    # reformat_csv("employment.csv")
    # reformat_csv("interest_rate.csv")
    pass