from fastapi import FastAPI, Request
import pandas as pd
import numpy as np
import uuid
import psycopg2
import json
import statsmodels.api as sm
from prophet import Prophet

app = FastAPI()

# PostgreSQL connection details
DB_PARAMS = {
    "dbname": "cigsutarztalepdb",
    "user": "cigsutarztalep",
    "password": "C!g$ut@rz.2025**",
    "host": "/var/run/postgresql"
}

# =====================================================
# ENSEMBLE WEIGHTS
# =====================================================
W_SARIMAX = 0.6
W_PROPHET = 0.4


@app.post("/forecast_arz_DEV")
async def forecast(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 12))  # months

    # =====================================================
    # 1. PREPROCESSING
    # =====================================================
    df = df[df["yearMonth"].notna()]
    df["yearMonth"] = pd.to_datetime(df["yearMonth"])
    df.set_index("yearMonth", inplace=True)

    df.drop(columns=["monthlyMilkQtyAkgida"], inplace=True, errors="ignore")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    df = df.rename(columns={"monthlyMilkQtyCountry": "milk_supply"})
    df = df.sort_index()

    target = "milk_supply"
    exog_cols = [c for c in df.columns if c != target]

    # Forecast index
    forecast_index = pd.date_range(
        start=df.index[-1] + pd.DateOffset(months=1),
        periods=periods,
        freq="MS"
    )

    # =====================================================
    # 2. SARIMAX
    # =====================================================
    sarimax_model = sm.tsa.statespace.SARIMAX(
        df[target],
        exog=df[exog_cols],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarimax_result = sarimax_model.fit(disp=False)

    future_exog = pd.DataFrame(index=forecast_index)
    for col in exog_cols:
        future_exog[col] = df[col].iloc[-periods:].values

    sarimax_forecast = sarimax_result.predict(
        start=forecast_index[0],
        end=forecast_index[-1],
        exog=future_exog,
        dynamic=False
    )

    # =====================================================
    # 3. PROPHET
    # =====================================================
    prophet_df = df.reset_index().rename(
        columns={"yearMonth": "ds", "milk_supply": "y"}
    )

    model_prophet = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    for col in exog_cols:
        model_prophet.add_regressor(col)

    model_prophet.fit(prophet_df[["ds", "y"] + exog_cols])

    future_prophet = pd.DataFrame({
        "ds": forecast_index
    })

    for col in exog_cols:
        future_prophet[col] = df[col].iloc[-periods:].values

    prophet_forecast = model_prophet.predict(future_prophet)
    prophet_forecast = prophet_forecast.set_index("ds")["yhat"]

    # =====================================================
    # 4. ENSEMBLE (FIXED WEIGHTS)
    # =====================================================
    ensemble_forecast = (
        W_SARIMAX * sarimax_forecast
        + W_PROPHET * prophet_forecast
    )

    # =====================================================
    # 5. SAVE TO DB
    # =====================================================
    result_dict = {
        str(k.date()): float(v)
        for k, v in ensemble_forecast.items()
    }

    result_id = str(uuid.uuid4())

    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO cigsut_schema.forecast_arz (id, results) VALUES (%s, %s)",
        (result_id, json.dumps(result_dict))
    )
    conn.commit()
    cur.close()
    conn.close()

    return {
        "result_id": result_id
    }


@app.get("/get_result_arz_DEV/{result_id}")
async def get_result(result_id: str):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        "SELECT results FROM cigsut_schema.forecast_arz WHERE id = %s",
        (result_id,)
    )
    row = cur.fetchone()
    cur.close()
    conn.close()

    if row:
        return row[0]
    else:
        return {"error": "ID not found"}


