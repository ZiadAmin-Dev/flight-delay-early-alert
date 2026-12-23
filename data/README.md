# Data README - 2015 Flight Delays and Cancellations

## Dataset
- **Name:** 2015 Flight Delays and Cancellations
- **Kaggle source:** https://www.kaggle.com/datasets/usdot/flight-delays
- **Original publisher:** US Bureau of Transportation Statistics (BTS), Airline On-Time Performance
  data, https://www.transtats.bts.gov/
- **Raw files** (in `data/raw/`):
  - `flights.csv` - 592 MB, 5,819,079 rows x 31 columns (one row per scheduled flight)
  - `airlines.csv` - 14 carriers, IATA code -> name
  - `airports.csv` - 322 airports with city, state and coordinates
- **Project use:** predict `is_delayed = ARRIVAL_DELAY >= 15` from schedule information only
  (see `docs/02_data_dictionary.md`).

## Download
This project does not download data at runtime. Either:
1. open the Kaggle page above and download `flights.csv`, `airlines.csv` and `airports.csv` into
   `data/raw/`, or
2. fetch the archive directly (the public file needs no Kaggle account):

```bash
curl -L -o flight-delays.zip https://www.kaggle.com/api/v1/datasets/download/usdot/flight-delays
unzip -o flight-delays.zip -d data/raw/
```

Do **not** rename or modify the raw files.

## Derived files (generated locally, git-ignored)
| File | How | What it is |
|---|---|---|
| `data/processed/flights_clean.csv` | `python scripts/build_dataset.py` | 5,714,007 rows x 32 columns (raw columns + `is_delayed`) |
| `data/processed/flights_model_sample.csv` | same script | stratified 100,000-flight modelling sample |
| `data/processed/split_indices.csv` | same script | saved stratified 80/20 split of the sample |
| `data/processed/full_data_scan.json` | same script | the full-file counts and rates quoted in Phases 1-3 |

## Licence / terms
- The underlying data is a US federal government work (BTS on-time performance) and is in the
  public domain. The Kaggle listing republishes it without additional restrictions.
- Cite the BTS Airline On-Time Performance dataset and the Kaggle listing in any write-up.

## Data handling rules
- `data/raw/` is never modified.
- All derived files are written to `data/processed/`.
- The raw 592 MB file is never committed.
- Every data-quality finding and cleaning decision is logged in `docs/03_decisions_log.md`.
