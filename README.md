# real-estate-analyzer

A FastAPI backend that evaluates fix-and-flip real estate investments: given a
property and a set of comparable sales, it estimates after-repair value (ARV),
renovation cost, market trend, expected profit/ROI, risk level, and a
buy/negotiate/pass recommendation with sensitivity analysis across five
scenarios.

## Architecture

Five independent analysis modules, orchestrated by the `/analyze/{property_id}`
endpoint:

```
Property + nearby Comparable sales
        │
        ▼
CompsSelector ── weighted similarity scoring (distance, sqft, beds, baths,
        │         age, lot size, property type, sale recency) → top N comps
        ▼
AVMModel ── After Repair Value estimate:
        │     • Comp-based CMA (weighted avg + $/sqft + median, blended)
        │     • Optional ML ensemble (RandomForest + GradientBoosting +
        │       LinearRegression on scaled features) when trained on
        │       historical sales — falls back to comps-only otherwise
        ▼
RenovationEstimator ── rule-based cost model (base $/sqft by renovation
        │                level + component costs: kitchen, bath, roof,
        │                HVAC, etc. + age-based multipliers)
        ▼
MarketForecaster ── linear-regression trend on comp sale-price-over-time
        │            + seasonal adjustment factors, projects ARV forward
        │            to the estimated sale date
        ▼
ProfitabilityScorer ── weighted 0–100 score (ROI, profit margin, market
                        trend, risk, liquidity, confidence) + risk-factor
                        checklist + buy/negotiate/pass recommendation +
                        5-scenario sensitivity analysis (best/worst case,
                        renovation overrun, market decline)
```

### Comp selection

`CompsSelector` scores each candidate comp against the subject property on
eight weighted features (distance via `geopy.geodesic`, square footage,
bedrooms, bathrooms, age, lot size, property type, sale recency), then keeps
the top 3–10 within a configurable radius and recency window.

### Valuation (AVM)

`AVMModel.predict_arv` blends three comp-based methods — similarity-weighted
average, price-per-square-foot, and adjusted median — into a single CMA
estimate, with confidence graded on comp count, price variance, and average
similarity. If historical training data is supplied, it also trains a
RandomForest/GradientBoosting/LinearRegression ensemble on scaled property
features and blends that in (75% comp-based / 25% ML) — otherwise it runs
comps-only, so the endpoint works correctly with zero training data.

### Risk & recommendation

`ProfitabilityScorer` checks five risk factors (thin margins, high
renovation-to-ARV ratio, market volatility, low valuation confidence, comp
scarcity/variance, and total-investment-exceeds-ARV) and produces a
risk-adjusted buy/negotiate/pass call with a maximum-justified-purchase-price
figure and a five-scenario sensitivity table.

## Running it

```bash
cd backend
pip install -r requirements.txt
python main.py
```

Server runs at `http://localhost:8000` (interactive docs at `/docs`).

```bash
# Seed a demo property + 2 comparables
curl -X POST http://localhost:8000/seed-sample-data

# Run the full analysis
curl -X POST http://localhost:8000/analyze/1 \
  -H "Content-Type: application/json" \
  -d '{"property_id": 1, "holding_period_months": 6, "selling_costs_percent": 6.0, "closing_costs_percent": 2.0}'
```

Bulk properties/comps can also be loaded via `POST /upload-csv`.

## Stack

FastAPI · SQLAlchemy (SQLite by default, swappable via `DATABASE_URL`) ·
scikit-learn (RandomForest, GradientBoosting, LinearRegression) · pandas /
NumPy · geopy · Pydantic

## Status

Backend is complete and fully functional end-to-end (comp selection → AVM →
renovation → market forecast → profitability scoring → sensitivity analysis).
The frontend is not yet built — the `/docs` interactive API page is the
current way to exercise it.
