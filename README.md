# NYC Airbnb Price Predictor

An end-to-end ML project that predicts nightly Airbnb prices for New York
City listings, with an emphasis on **explainability** (SHAP) and
**deployment** (a Streamlit app), built as a portfolio piece.

## Why this matters

Hosts on Airbnb routinely under- or over-price new listings because
there's no simple way to answer "what should a place like mine, in this
neighbourhood, cost?" A price-prediction model helps:

- **Hosts** set a competitive, data-backed opening price for a brand-new
  listing, before any bookings or reviews exist.
- **The platform** offer smarter pricing suggestions during listing
  creation, and identify listings that are significantly mispriced
  relative to comparable properties.

This project deliberately frames the problem as **pricing a new/unlisted
property**: all post-booking signals (review counts, review scores,
`reviews_per_month`) are excluded from the feature set, since a brand-new
listing has none of that history yet. Using them would leak future
information a real "what should I price this at?" tool would never have.

## Approach summary

1. **Clean** the raw `listings.csv` — parse the price string, drop
   ~1% of rows with extreme/implausible prices, and handle missing values
   with a column-specific rationale (see `src/data_prep.py`) rather than a
   blanket drop or fill.
2. **Engineer features**: distance-to-city-center (Haversine from a fixed
   reference point), simple explainable text features from the
   description (length, keyword flags), amenity count + curated amenity
   flags, and category-dtype encoding of neighbourhood/room type/etc.
3. **Model**: compare Linear Regression (Ridge baseline), Random Forest,
   LightGBM, and XGBoost on a 70/15/15 train/val/test split, then tune
   LightGBM with Optuna (5-fold CV RMSE objective).
4. **Explain**: SHAP `TreeExplainer` on the final LightGBM model — global
   feature importance plus individual waterfall explanations.
5. **Deploy**: a Streamlit app that takes user-entered listing details,
   runs them through the exact same feature pipeline used in training, and
   shows the predicted price plus a SHAP waterfall for that specific
   prediction.

## Key findings (from the dev-data pipeline run — re-validate on real data)

- Price is strongly right-skewed with a small number of implausible
  outliers (near-$0 and absurdly high listings), trimmed via quantile
  cutoffs rather than an arbitrary threshold.
- `room_type` and `accommodates` (capacity) are the strongest global price
  drivers, followed by borough and a handful of description
  keywords/amenities — consistent with real-world NYC market intuition.
- Price is visibly spatially clustered around central Manhattan, which
  motivated the `distance_to_center_km` feature.
- LightGBM and XGBoost both outperform the linear baseline and Random
  Forest on every metric — nonlinear interactions between location, size,
  and room type matter, and gradient boosting captures them more
  efficiently than a single Random Forest configuration here. LightGBM is
  slightly ahead in this run, while XGBoost remains a strong alternative
  benchmark.
- Hyperparameter tuning gave a modest improvement over LightGBM's
  defaults; the larger performance gain came from model family choice, not
  tuning — worth stating honestly rather than overselling the tuning step.

## Model performance comparison (test set, dev-data run)

| model              |   RMSE  |   MAE   |   R2   |
|:-------------------|--------:|--------:|-------:|
| Linear (Ridge)     |  189.96 |  111.8  | 0.4563 |
| Random Forest      |  160.19 |  83.321 | 0.6133 |
| LightGBM (default) |  152.74 |  79.908 | 0.6484 |
| XGBoost            |  150.33 |  77.452 | 0.6595 |
| LightGBM (tuned)   |  149.41 |  77.203 | 0.6636 |

*(Regenerated automatically each time `notebooks/03_modeling_explainability.ipynb`
runs, and saved to `app/model_artifacts/model_comparison.csv`.)*

## Project structure

```
airbnb-price-predictor/
├── data/
│   ├── raw/                     # listings.csv goes here
│   ├── processed/                # (reserved for any cached intermediate data)
│   └── download_data.py          # fetches the real Inside Airbnb NYC snapshot
├── notebooks/
│   ├── 01_eda.ipynb                        # data quality audit + EDA
│   ├── 02_feature_engineering.ipynb        # feature build + rationale
│   └── 03_modeling_explainability.ipynb    # train/tune/compare + SHAP
├── src/
│   ├── data_prep.py       # cleaning, missing-value logic
│   ├── features.py        # feature engineering, shared by notebooks + app
│   ├── train.py            # splitting, model training, tuning, artifact saving
│   └── explain.py          # SHAP helpers, shared by notebook + app
├── app/
│   ├── streamlit_app.py
│   └── model_artifacts/    # saved model.pkl, category maps, comparison table
├── requirements.txt
└── README.md
```

## Running it locally

```bash
git clone https://github.com/marawan-mogeb/airbnb-price-predictor.git
cd airbnb-price-predictor
pip install -r requirements.txt

# 1. Get the data (real Inside Airbnb NYC snapshot)
python data/download_data.py

# 2. Run the notebooks in order (01 -> 02 -> 03) to clean data, engineer
#    features, train/tune models, and save artifacts to app/model_artifacts/
jupyter notebook notebooks/

# 3. Launch the app (reads the artifacts saved by notebook 03)
streamlit run app/streamlit_app.py
```

The app will be available at `http://localhost:8501`.

### App screenshot

![Output example](example/output_example.png)

## Modeling decisions & rationale (quick reference)

| Decision | Rationale |
|---|---|
| Drop review/rating columns entirely | Post-booking data; leaks future info for a "new listing" pricing use case |
| Quantile + hard-floor price trimming, not clipping | Removes implausible entries without distorting the real price distribution |
| Column-specific missing-value handling | Missingness isn't random (e.g. no host response ≠ average response); blanket imputation would hide real signal |
| `category` dtype instead of one-hot for neighbourhoods | 200+ neighbourhood levels — one-hot would bloat dimensionality and hurt linear model stability |
| Ridge (not plain OLS) for the baseline | Correlated features (bedrooms/beds/accommodates) cause unstable OLS coefficients |
| Random train/val/test split (no time or neighbourhood holdout) | Single point-in-time snapshot (no leakage risk from time); task is pricing within known neighbourhoods, not generalizing to unseen ones |
| Optuna on 5-fold CV RMSE, not a single val split | A single split can be noisy; CV gives a more stable optimization target |
| Rule-based keyword/length text features over an embedding/sentiment model | Every feature stays individually explainable in SHAP; avoids a heavy extra dependency for uncertain gain |
| SHAP `TreeExplainer` (not `KernelExplainer`) | Exact and fast for tree models — no approximation needed for our model type |

## Limitations (honest discussion)

- **Data recency**: Inside Airbnb snapshots are a single point in time;
  prices, neighbourhoods, and host behavior shift over months, and this
  model is not automatically retrained as new snapshots are released.
- **Geographic generalizability**: the model is trained on NYC only and
  encodes NYC-specific neighbourhood/borough categories. It will not
  transfer to another city without retraining on that city's data, and the
  `distance_to_center_km` reference point is hardcoded to NYC's center.
- **No seasonality modeling**: `listings.csv` is one row per listing, not
  per night, so it has no repeat observations to model seasonality from.
  Inside Airbnb's separate `calendar.csv` would be needed for a
  night-by-night, season-aware price model — out of scope here.
- **New-listing framing has a ceiling**: by deliberately excluding review
  history, the model can't capture the (real) fact that reviews and
  reputation do affect what guests will pay for an *established* listing —
  it answers "what's a reasonable starting price," not "what should this
  specific, reviewed listing charge tonight."
- **No text embeddings/sentiment model**: keyword flags are simple and
  explainable but will miss nuanced description quality signals a
  full NLP model might capture.