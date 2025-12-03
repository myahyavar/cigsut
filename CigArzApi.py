from fastapi import FastAPI, Request
import pandas as pd
import numpy as np
import uuid
import psycopg2
import json
import statsmodels.api as sm

app = FastAPI()

# PostgreSQL connection details
DB_PARAMS = {
    "dbname": "cigsutarztalepdb",
    "user": "cigsutarztalep",
    "password": "C!g$ut@rz.2025**",
    "host": "/var/run/postgresql"
}

@app.post("/forecast_arz")
async def forecast(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 12))  # default 12 months

    # --- 1. Basic preprocessing (same as before) ---
    df = df[df["yearMonth"].notna()]
    df["yearMonth"] = pd.to_datetime(df["yearMonth"])
    df.set_index("yearMonth", inplace=True)
    df.drop(columns=["monthlyMilkQtyAkgida"], inplace=True, errors="ignore")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    df = df.rename(columns={"monthlyMilkQtyCountry": "milk_supply"})
    df = df.sort_index()

    # Forecast horizon
    forecast_start = df.index[-1] + pd.DateOffset(months=1)
    forecast_index = pd.date_range(start=forecast_start, periods=periods, freq='MS')

    # --- 2. SARIMAX MODEL USING **ALL EXOGENOUS VARIABLES** ---

    train = df.copy()  # entire history is train

    target = "milk_supply"
    exog_cols = [col for col in train.columns if col != target]   # USE ALL EXOGS

    y_train = train[target]
    X_train = train[exog_cols]

    # Fit SARIMAX
    sarimax_model = sm.tsa.statespace.SARIMAX(
        y_train,
        exog=X_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarimax_result = sarimax_model.fit(disp=False)

    # Build exogenous matrix for forecast period
    future_exog = pd.DataFrame(index=forecast_index)

    for col in exog_cols:
        last_val = train[col].iloc[-1]            # last known value
        future_exog[col] = np.repeat(last_val, periods)

    # Predict
    sarimax_forecast = sarimax_result.predict(
        start=forecast_index[0],
        end=forecast_index[-1],
        exog=future_exog,
        dynamic=False
    )

    # --- 3. Save result to DB (same as before) ---

    result_dict = {str(k.date()): float(v) for k, v in sarimax_forecast.items()}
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

    return {"result_id": result_id}


@app.get("/get_result_arz/{result_id}")
async def get_result(result_id: str):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute("SELECT results FROM cigsut_schema.forecast_arz WHERE id = %s", (result_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()

    if row:
        return row[0]
    else:
        return {"error": "ID not found"}


