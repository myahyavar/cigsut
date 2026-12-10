from fastapi import FastAPI, Request, HTTPException
from fastapi.concurrency import run_in_threadpool
import pandas as pd
import numpy as np
import uuid
import os
import json
import itertools
import logging
import warnings
import psycopg2
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import xgboost as xgb

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").disabled = True  # silence Stan logs during Prophet fit

app = FastAPI()

# PostgreSQL connection details (same DB as the Arz API; env vars override)
DB_PARAMS = {
    "dbname": os.getenv("CIGSUT_DB_NAME", "cigsutarztalepdb"),
    "user": os.getenv("CIGSUT_DB_USER", "cigsutarztalep"),
    "password": os.getenv("CIGSUT_DB_PASSWORD", "C!g$ut@rz.2025**"),
    "host": os.getenv("CIGSUT_DB_HOST", "/var/run/postgresql"),
}

# Own results table, like Arz (forecast_arz) and Fiyat (forecast_fiyat).
# Same columns as forecast_arz: (id, results-JSON {date: forecast}).
RESULTS_TABLE = "cigsut_schema.forecast_talep"

# =====================================================
# INPUT
# =====================================================
DATE_COL = "yearMonth"
TARGET_COL = "monthlyMilkQty"   # monthly total milk demand (kg)
MIN_MONTHS = 36                 # SARIMAX D=1 (s=12) + XGBoost lag12 need a few seasons

# =====================================================
# ENSEMBLE WEIGHTS — EWA (alpha = 2.5)
# Fixed from notebook §16: w_i = (1/MAPE_i)^2.5 / sum_j (1/MAPE_j)^2.5
# Validation MAPEs (train 2018-01→2023-06, val 2023-07→2024-06):
#   SARIMAX 4.598%, Prophet 3.531%, XGBoost 3.071%
# =====================================================
W_SARIMAX = 0.176
W_PROPHET = 0.341
W_XGBOOST = 0.483

# =====================================================
# MODEL SETTINGS (from notebook)
# =====================================================
# The notebook's AIC grid search picked (0,1,1)x(1,1,1,12) on every window.
# Set SARIMAX_GRID_SEARCH = True to re-run the 32-model search on each call.
SARIMAX_ORDER = (0, 1, 1)
SARIMAX_SEASONAL_ORDER = (1, 1, 1, 12)
SARIMAX_GRID_SEARCH = False

XGB_LAGS = [1, 2, 3, 6, 12]
XGB_FEATS = [f"lag{L}" for L in XGB_LAGS] + ["month", "month_sin", "month_cos", "t"]
XGB_PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.05,
    subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, random_state=42,
)


# =====================================================
# MODELS
# =====================================================
def sarimax_forecast(ts, forecast_index):
    order, sorder = SARIMAX_ORDER, SARIMAX_SEASONAL_ORDER

    if SARIMAX_GRID_SEARCH:
        best_aic = np.inf
        for o in itertools.product([0, 1], repeat=3):
            for so in itertools.product([0, 1], [1], [0, 1]):
                try:
                    f = SARIMAX(ts, order=o, seasonal_order=so + (12,),
                                enforce_stationarity=False,
                                enforce_invertibility=False).fit(disp=False)
                    if f.aic < best_aic:
                        best_aic, order, sorder = f.aic, o, so + (12,)
                except Exception:
                    continue

    fit = SARIMAX(ts, order=order, seasonal_order=sorder,
                  enforce_stationarity=False,
                  enforce_invertibility=False).fit(disp=False)
    pred = fit.get_forecast(len(forecast_index)).predicted_mean
    return pd.Series(np.asarray(pred), index=forecast_index)


def prophet_forecast(ts, forecast_index):
    prophet_df = ts.reset_index()
    prophet_df.columns = ["ds", "y"]

    model = Prophet(
        seasonality_mode="multiplicative",
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
    )
    model.fit(prophet_df)

    pred = model.predict(pd.DataFrame({"ds": forecast_index}))
    return pd.Series(pred["yhat"].values, index=forecast_index)


def _xgb_features(s):
    d = pd.DataFrame({"y": s})
    for L in XGB_LAGS:
        d[f"lag{L}"] = d["y"].shift(L)
    d["month"] = d.index.month
    d["month_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    d["month_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    d["t"] = np.arange(len(d))
    return d


def xgboost_forecast(ts, forecast_index):
    d = _xgb_features(ts).dropna()
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(d[XGB_FEATS], d["y"])

    # recursive: each prediction feeds the next step's lag features
    hist = list(ts.values)
    t0 = len(ts)
    preds = []
    for i, dt in enumerate(forecast_index):
        row = {f"lag{L}": hist[-L] for L in XGB_LAGS}
        row["month"] = dt.month
        row["month_sin"] = np.sin(2 * np.pi * dt.month / 12)
        row["month_cos"] = np.cos(2 * np.pi * dt.month / 12)
        row["t"] = t0 + i
        p = float(model.predict(pd.DataFrame([row])[XGB_FEATS])[0])
        preds.append(p)
        hist.append(p)
    return pd.Series(preds, index=forecast_index)


def run_forecast(df, periods):
    # =====================================================
    # 1. PREPROCESSING
    # =====================================================
    df = df[df[DATE_COL].notna()].copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL]).dt.to_period("M").dt.to_timestamp()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    ts = (
        df.groupby(DATE_COL)[TARGET_COL].sum(min_count=1)
        .sort_index()
        .asfreq("MS")                      # fill missing months with NaN
    )
    ts = ts.interpolate(method="time").ffill().bfill()
    ts.index.name = DATE_COL

    if len(ts) < MIN_MONTHS:
        raise HTTPException(
            status_code=400,
            detail=f"At least {MIN_MONTHS} months of data required, got {len(ts)}."
        )

    forecast_index = pd.date_range(
        start=ts.index[-1] + pd.DateOffset(months=1),
        periods=periods,
        freq="MS"
    )

    # =====================================================
    # 2. BASE MODELS
    # =====================================================
    sarimax_pred = sarimax_forecast(ts, forecast_index)
    prophet_pred = prophet_forecast(ts, forecast_index)
    xgboost_pred = xgboost_forecast(ts, forecast_index)

    # =====================================================
    # 3. ENSEMBLE (EWA alpha=2.5, FIXED WEIGHTS)
    # =====================================================
    return (
        W_SARIMAX * sarimax_pred
        + W_PROPHET * prophet_pred
        + W_XGBOOST * xgboost_pred
    )


@app.post("/forecast_talep_DEV")
async def forecast(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 12))  # months

    if periods < 1:
        raise HTTPException(status_code=400, detail="periods must be >= 1")
    missing = {DATE_COL, TARGET_COL} - set(df.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing fields: {sorted(missing)}")

    # model training is CPU-bound; keep it off the event loop
    ensemble_forecast = await run_in_threadpool(run_forecast, df, periods)

    # =====================================================
    # 4. SAVE TO DB
    # =====================================================
    result_dict = {
        str(k.date()): float(v)
        for k, v in ensemble_forecast.items()
    }

    result_id = str(uuid.uuid4())

    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        f"INSERT INTO {RESULTS_TABLE} (id, results) VALUES (%s, %s)",
        (result_id, json.dumps(result_dict))
    )
    conn.commit()
    cur.close()
    conn.close()

    return {
        "result_id": result_id
    }


@app.get("/get_result_talep_DEV/{result_id}")
async def get_result(result_id: str):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        f"SELECT results FROM {RESULTS_TABLE} WHERE id = %s",
        (result_id,)
    )
    row = cur.fetchone()
    cur.close()
    conn.close()

    if row:
        return row[0]
    else:
        return {"error": "ID not found"}
