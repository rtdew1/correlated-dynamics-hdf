# Data

The estimation data are an IRI household panel of brand choices. That panel is licensed and is not in this
package. The lookup tables that come with it and the public macroeconomic series are included. The counts
below are computed from the panel by `scripts/exhibits/tab08_data_summary.py`
(`outputs/metrics/tab08_data_summary.json`).

## The IRI panel (`cat.csv`, not included)

The panel comes from the IRI BehaviorScan household panel in the IRI Academic Data Set (Bronnenberg, Kruger
and Mela 2008). It covers 7 categories (coffee, paper towels, soda, toilet tissue, cold cereal, mustard,
ketchup) and 31 brands, over 48 quarters from January 2001 through December 2012, for 3,292 households. The
file has 2,062,307 purchase rows. Dropping purchases of each category's composite "other" brand, as the model
code does, leaves 1,676,173:

| Category | Brands | Purchases |
|---|---|---|
| Coffee | 4 | 120,594 |
| Paper towels | 4 | 120,003 |
| Soda | 6 | 625,283 |
| Toilet tissue | 5 | 175,699 |
| Cold cereal | 6 | 531,022 |
| Mustard | 3 | 35,041 |
| Ketchup | 3 | 68,531 |

**`cat.csv` is not distributed.** The panel was obtained under an academic data agreement with Information
Resources Inc. (now Circana), dated 17 September 2019. That agreement permits publication of research results but
not disclosure of the data to any other party, nor its posting or distribution in any electronic form, without the
provider's written consent (paragraphs 3(a) and 3(b)). The file is therefore in no version of this package.

**How to obtain it.** Request the IRI Academic Data Set from Circana under an academic data-use agreement.
Then build `cat.csv` from the raw BehaviorScan files and place it at `data/cat.csv`, where `hdf/paths.py`
looks for it. The journal's replication package contains the R scripts that build it (`processing/`, with
their own `README.md`); the sample rules and the schema below describe the result. How long access takes depends on the agreement; the
authors cannot give a typical wait.

Citation: Bronnenberg, Bart J., Michael W. Kruger, and Carl F. Mela (2008), "Database Paper: The IRI
Marketing Data Set," *Marketing Science*, 27 (4), 745-748.

### Sample rules (Section 2 of the paper)

- **Households and stores.** Households from the BehaviorScan consumer panel shopping in the 10 stores in
  which IRI tracked prices throughout the 12 years.
- **Brands.** UPCs are aggregated to brands, and the top brands by share are kept. A brand is excluded if its
  price is missing from an IRI store for more than 100 consecutive weeks. This leaves 3 to 6 brands per
  category, covering 60-90% of category share and always including a private label. All other brands form
  a composite brand.
- **Price.** The volume-normalized unit price, aggregated to brand by store by week with volume-share weights.
- **Promotion.** A UPC is on promotion when its total price reduction exceeds 5% (the procedure of Gordon,
  Goldfarb and Li 2013). It is aggregated to the brand the same way as price.
- **Customers.** Only households active in both the first 6 and the last 6 quarters are kept. That leaves the
  3,292 households and the 1,676,173 purchases above, once composite-brand purchases are dropped. 80% bought
  in all seven categories, and all bought in at least two.
- **Time.** Dynamics are quarterly, over 48 quarters. Models are trained on quarters 1-44 and tested on 45-48
  (2012).

### Schema of `cat.csv`

There is one row per purchase occasion in a category. The file is comma-separated with a header, and `NA`
marks a missing value. The meanings follow `hdf/data_processing.py`, which lower-cases the column names when
it reads the file.

| Column | Meaning |
|---|---|
| `PANID` | IRI panelist (household) identifier. Not used by the model code. |
| `WEEK` | IRI week number, 1114 to 1739; `dates.csv` maps it to calendar dates (week 1114 begins 2001-01-01). Not used by the model code. |
| `sub_id` | The chosen brand: its code within the category, matching `sub_id` in `<category>_brand_table.csv`. 0 is the composite of all other brands; `data_processing.process_iri` drops those rows and zero-indexes the rest in code order. |
| `price1`..`price6` | Price of brand `sub_id` = 1..6 of the purchase's category at that occasion (see the price rule above). `NA` where the category has fewer brands: coffee 4, paper towels 4, soda 6, toilet tissue 5, cold cereal 6, mustard 3, ketchup 3. |
| `promotion1`..`promotion6` | The volume share of brand 1..6 sold on promotion: a continuous value in [0, 1], not a 0/1 flag. `NA` as for price. |
| `Quarter` | Quarter index 1..48 (1 = 2001 Q1); the model's time period after zero-indexing. |
| `category_id` | Category 1..7, as in `category_table.csv`. |
| `id` | Sequential household index 1..3,292; the person index in the model (`simple_panid` in the code). |
| `obs_quarter` | Running count of the household's purchases within the quarter and category (1, 2, ...). Not used by the model code. |

## Lookup tables (included)

These come with the IRI panel and contain no household or purchase records.

- `category_table.csv`: the category name and `category_id` for each category (coffee, paptowel, soda,
  toitisu, coldcer, mustard, ketchup).
- `<category>_brand_table.csv`: the brand name (`sub_brand`) for each brand code `sub_id`; row 0 is the
  composite brand. The rows of `soda_brand_table.csv` are not in `sub_id` order; the code always matches names
  to brands by `sub_id`, never by row position.
- `dates.csv`: IRI week (`Week`) to calendar week start and end, year, month and quarter (`Week_start`,
  `Week_end`, `Year`, `Month`, `Qtr`, `MonthID`, `QtrID`), 887 weeks.

## Macroeconomic series (`macro/`, included)

The observed-factor models (Web Appendix D) use three public series from FRED (Federal Reserve Bank of St.
Louis), January 2001 through December 2012:

| Series | What it is | Source | Frequency | File |
|---|---|---|---|---|
| CPIAUCSL | Consumer Price Index for All Urban Consumers: All Items in U.S. City Average | U.S. Bureau of Labor Statistics | monthly, 144 observations | `macro/raw/cpi_urban.csv` |
| CE16OV | Employment Level (civilian employment) | U.S. Bureau of Labor Statistics | monthly, 144 observations | `macro/raw/employment.csv` |
| DFF | Federal Funds Effective Rate | Board of Governors of the Federal Reserve System | daily, 4,383 observations | `macro/raw/interest_rate.csv` |

The download date was not recorded. The three raw files entered the authors' repository on 2025-10-17, so
they were downloaded on or before that date. FRED revises some series, so a fresh download may differ
slightly. Use the files here to reproduce the paper.

- `macro/raw/`: the FRED downloads, as `observation_date` and the series id.
- `macro/processed/`: one file per series, `quarterly_<name>.csv`, holding the quarterly mean of each series
  over its monthly or daily observations. `macro/macroecon_data_process.py:reformat_csv()` writes these
  files.
- `macro/macro_combined.csv`: the three quarterly series side by side for the 48 quarters (`quarter`,
  `avg_cpi_urban`, `avg_employment`, `avg_interest_rate`). This is the file the observed-factor fits read.
  No committed code writes this join. It equals the join of the three processed files on `quarter`, with a
  largest absolute difference of 0.

Citations:

- U.S. Bureau of Labor Statistics, Consumer Price Index for All Urban Consumers: All Items in U.S. City
  Average [CPIAUCSL], retrieved from FRED, Federal Reserve Bank of St. Louis.
- U.S. Bureau of Labor Statistics, Employment Level [CE16OV], retrieved from FRED, Federal Reserve Bank of St.
  Louis.
- Board of Governors of the Federal Reserve System (US), Federal Funds Effective Rate [DFF], retrieved from
  FRED, Federal Reserve Bank of St. Louis.
