# NYC Taxi Fare Predictor

Predict what a New York City yellow taxi ride will cost before you get in.

Trained on 3.2 million real trips from January 2025. Average error is about **83 cents**.

## What it does

You pick a pickup spot and a dropoff spot from a dropdown of real place names ("Manhattan — Midtown Center"), set the time and day, and the app tells you what the meter will probably say.

There are three pieces:

| Piece | What it is | Where |
|---|---|---|
| The model | An XGBoost regressor trained on cleaned taxi records | `models/xgb_fare_model.pkl` |
| The API | FastAPI service that checks the input and returns a prediction | `app/main.py` |
| The app | Streamlit page people actually click on | `app/streamlit_app.py` |

The Streamlit app calls the OpenRouteService API to work out the real driving distance and travel time between the two places you picked, so you don't have to guess.

---

## Results

| Model | Mean error (MAE) | RMSE | R² |
|---|---|---|---|
| Linear Regression (first pass) | $1.47 | $4.08 | 0.936 |
| Linear Regression (cleaner segments) | $1.31 | $3.15 | 0.954 |
| **XGBoost (final)** | **$0.76** | **$1.86** | **0.984** |
| XGBoost with log target | worse on both segments | — | — |

**The honest headline number is MAE $0.83 ± $0.07**, not $0.76. The $0.76 comes from one single train/test split. The $0.83 comes from 5-fold time-series cross-validation, which is the number I'd actually defend.

MAE just means: on average, the prediction is off by that much in dollars.

Broken down by trip type:

| Trip type | Mean error |
|---|---|
| Standard metered | $0.78 |
| JFK flat rate | $0.21 |
| Newark | $2.16 |

---

## Quickstart

**You need:** Python 3.12, git, and a free [OpenRouteService](https://openrouteservice.org/) API key.

```bash
git clone https://github.com/GAJJARORIGINS/nyc-taxi-fare-predictor.git
cd nyc-taxi-fare-predictor

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux

pip install -r requirements.txt
```

Make a `.env` file in the project root:

```
ORS_API_KEY=your_key_here
```

Then run the two servers in **two separate terminals**:

```bash
# terminal 1 — the API
uvicorn app.main:app --reload

# terminal 2 — the web app
streamlit run app/streamlit_app.py
```

- API: http://127.0.0.1:8000 (docs at `/docs`)
- App: http://localhost:8501

The trained model is already in the repo, so you don't need to download any data or retrain anything to try it.

### If you want to retrain

The raw trip files are too big for git, so they aren't here. Grab January 2025 Yellow Taxi from the [NYC TLC data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), drop the parquet into `data/raw/`, and run the notebooks in order (`01` → `04`).

---

## The data

NYC Taxi & Limousine Commission Yellow Taxi records, **January 2025 only**.

- Started with **3,475,226 rows × 20 columns**
- Ended with **3,167,924 rows × 21 columns** after cleaning

Worth knowing what this dataset is *not*: yellow cabs only. No Uber, no Lyft, no green cabs. That's roughly 100k trips a day, or about 3–5% of all NYC ride volume. So this predicts yellow taxi fares, not "the cost of getting around New York."

### Cleaning rules

Every rule below came from actually looking at the numbers, not from a checklist.

| Rule | Why |
|---|---|
| Fill missing `passenger_count` with 1 | It's the mode — 2.3M of 2.9M valid rides |
| Drop `fare_amount` < 0 | Those are refunds, not fares (144,118 rows, 4.15%) |
| Cap `fare_amount` at $500 | 99.99th percentile was ~$300, then it jumped to $863,372 |
| Drop `trip_distance` ≤ 0 | Impossible (90,893 rows) |
| Cap `trip_distance` at 100 miles | Raw max was 88,000 miles |
| Drop `passenger_count` == 0 | Impossible (24,656 rows) |
| Drop `trip_duration_min` ≤ 0 | Dropoff logged before pickup |
| Cap `trip_duration_min` at 240 min | 99.9th percentile was 99 min, so 240 leaves 2.4x headroom |
| Fill missing `RatecodeID` with 1 | 413,187 rows — checked, they behave like standard trips |
| Drop `RatecodeID` 4, 5, 6 | Nassau / negotiated / group rides. Prices aren't predictable by design (21,265 rows) |
| Drop `RatecodeID` 99 | Undocumented code, no way to interpret it (39,072 rows) |

Total removed: **7.03%**.

---

## The bug that was worth the time

My first cleaning pass dropped **19%** of the data. My own math said it should have been 7–8%. That gap was too big to shrug off, so I stopped and tested each filter one at a time instead of running them all together.

The culprit: 540,149 rows had a null `passenger_count`. In pandas, a null silently fails a `> 0` comparison — it doesn't raise an error, it just returns False and the row quietly disappears. So the filter was deleting half a million rows that I intended to keep, and nothing anywhere told me.

The fix was ordering: fill the nulls **before** filtering, not after. Data loss dropped to the expected 7.03%.

The lesson I took from it is that "the code ran without errors" and "the code did what I meant" are two completely different claims.

---

## What the data showed

**Distance drives fare.** The scatter plot shows a clear upward cloud. That's the core signal, and it's why even a linear model gets R² 0.94.

**The $70 JFK flat rate showed up four separate ways** before I ever looked at the rate code column:
1. A bump in the fare histogram at $70
2. A horizontal stripe across the distance-vs-fare scatter plot
3. Long trips (10+ miles) had a median of exactly $70.00
4. `RatecodeID = 2` with 88,159 trips

Four independent signals pointing at the same thing is how you know it's real and not a plotting artifact.

**Trip segments:**

| Segment | Trips | Median fare |
|---|---|---|
| Short (under 2 mi) | 1.86M | $9.30 |
| Medium (2–10 mi) | 1.15M | $19.80 |
| Long (10+ mi) | 226k | $70.00 |

**5 AM has the highest average fare ($25.50) — but rides are not more expensive at 5 AM.** I checked the hypothesis instead of writing the obvious "surge pricing" line: 7.19% of 5 AM trips are JFK runs, versus 2–3% in the afternoon. It's the *mix* of trips that changes, not the prices. Filtering down to standard-meter trips only flattened the curve completely.

**Day of week on its own is weak** — the spread across the whole week is only about $1.75 ($17.15 to $18.90). But the day × hour heatmap showed real interaction: a weekday 4–5 AM airport corridor, and weekend late nights being *cheaper* than weekday late nights. Party rides versus airport runs.

**Minute-of-hour has no signal at all** — completely flat bars. A negative result, but a useful one: it saved me from engineering a feature that would have added nothing.

---

## Features

20 features go into the model:

`passenger_count`, `trip_distance`, `trip_duration_min`, `PULocationID`, `DOLocationID`, `pickup_hour`, `pickup_dayofweek`, `pickup_month`, `is_weekend`, `is_rush_hour`, `is_late_night`, `is_airport_trip`, `RatecodeID_1.0`, `RatecodeID_2.0`, `RatecodeID_3.0`, `payment_type_0` through `payment_type_4`

### What I deliberately left out

`total_amount`, `tip_amount`, and every surcharge, fee and tax. These are all either calculated from the fare or added on top of it. Including them would leak the answer into the input and produce a beautiful, meaningless R².

---

## Why XGBoost beat linear regression

The JFK segment is the whole story. Linear regression got $7.50 mean error there. XGBoost got $0.21.

A linear model adds its features together — more distance always means more fare, by a fixed amount. It physically cannot express the rule "*if* this is a JFK flat-rate trip, ignore distance entirely and charge $70." A tree can, because a tree branches: check the condition first, then apply a different rule underneath it.

That's not a tuning difference. It's a difference in what the two model types are capable of representing.

**Final parameters:**

```python
XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist"
)
```

---

## How I validated it

A random train/test split on time-series data can leak the future into the past, so I checked two more ways:

- **Time-aware split** (train on earlier days, test on later ones): MAE $0.77, R² 0.9839. Basically unchanged from the random split, which tells me there's no leakage inside a single month.
- **5-fold TimeSeriesSplit cross-validation:** MAE $0.829 ± $0.069, R² 0.9807 ± 0.0035.

The cross-validated number with its error bar is the one I report.

---

## Known limits

- **Long trips are the weak spot.** Over 10 miles, MAE is $1.32 versus $0.73 for short trips. There's simply less training data out at that tail.
- **Log-transforming the target was tested and rejected.** It made both segments worse, so it's not in the final model. Trying it and throwing it out is part of the record.
- **One month of data.** January only, so the model has never seen summer, holidays, or a fare change. It also can't learn seasonality it was never shown.
- **Yellow cabs only.** See the data section above.
- **Fare changes break it.** If the TLC raises rates, the model is wrong until it's retrained.

---

## Project structure

```
nyc-taxi-fare-predictor/
├── app/
│   ├── main.py               FastAPI backend
│   └── streamlit_app.py      Streamlit frontend
├── models/
│   ├── xgb_fare_model.pkl    Trained model (4.4 MB)
│   └── feature_names.pkl     Column order — matters, see below
├── data/
│   ├── raw/                  TLC parquets, zone lookup, shapefile (gitignored)
│   └── processed/            Cleaned data, features, zone centroids
├── notebooks/
│   ├── 01_first_look.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_features.ipynb
│   └── 04_modeling.ipynb
├── reports/
├── build_centroids.py        One-time: shapefile → lat/long CSV
└── requirements.txt
```

Two implementation details that took real debugging and are easy to get wrong:

- **`build_features()` in the API mirrors the training feature engineering exactly.** If the two ever drift apart, predictions go quietly wrong instead of loudly failing.
- **The API reorders columns with `[feature_names]` before predicting.** XGBoost matches features by position, not by name. Wrong order, wrong answer, no error message.

`build_centroids.py` converts the TLC shapefile into `data/processed/taxi_zone_centroids.csv` — 263 zones with lat/long. It's a one-time job, so the app never needs geopandas or shapefiles at runtime.

---

## Built with

Python 3.12 · pandas · XGBoost · scikit-learn · FastAPI · Pydantic · Streamlit · geopandas (one-time) · OpenRouteService API · python-dotenv

The API key lives in `.env`, which is gitignored. It is not in this repo and never was.

---

## What's next

- [ ] Deploy to Hugging Face Spaces for a public URL
- [ ] Dockerize
- [ ] Train on more months to cover seasonality
- [ ] More training data at the long-trip tail to close the $1.32 gap

---

## Data source

[NYC Taxi & Limousine Commission Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). The TLC publishes the data but did not create it and makes no accuracy guarantees about it.
