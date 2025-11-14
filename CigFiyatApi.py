from fastapi import FastAPI, Request
import pandas as pd
import numpy as np
import uuid
import psycopg2
import json
from prophet import Prophet

app = FastAPI()

# PostgreSQL connection details
DB_PARAMS = {
    "dbname": "cigsutarztalepdb",
    "user": "cigsutarztalep",
    "password": "C!g$ut@rz.2025**",
    "host": "/var/run/postgresql"
}

@app.post("/forecast_fiyat")
async def forecast_price(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 8))  # default 8 quarters

    # --- 1. Preprocessing (same structure as before) ---
    df = df[df["yearMonth"].notna()]
    df["yearMonth"] = pd.to_datetime(df["yearMonth"])
    df.set_index("yearMonth", inplace=True)
    df.drop(columns=["monthlyMilkQtyAkgida"], inplace=True, errors="ignore")

    # Interpolate all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    # Keep only numeric columns and rename target
    df = df.select_dtypes(include=[np.number])
    df = df.rename(columns={"rawMilkRecommPrice": "milk_price"})

    # --- 2. Resample to quarterly (3-month averages) ---
    df_q = df.resample("Q").mean()

    # Future quarterly index (quarters after the last observed one)
    forecast_index = pd.date_range(
        start=df_q.index[-1] + pd.offsets.QuarterEnd(), 
        periods=periods, 
        freq="Q"
    )

    # --- 3. Prophet-only model on quarterly data ---

    # Prepare Prophet-compatible dataframe
    df_prophet = df_q.reset_index()
    # The index name after resample is usually "yearMonth"
    idx_name = df_q.index.name or "yearMonth"
    df_prophet = df_prophet.rename(columns={idx_name: "ds", "milk_price": "y"})

    # Define and configure Prophet model
    model_prophet = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.5,
        changepoint_range=0.95
    )

    # Fit on all available quarterly data
    model_prophet.fit(df_prophet)

    # Build future dataframe from our explicit quarterly index
    future = pd.DataFrame({"ds": forecast_index})

    # Predict
    forecast_prophet = model_prophet.predict(future)
    prophet_forecast = forecast_prophet.set_index("ds")["yhat"]

    # --- 4. Save result to DB (same as before) ---

    # Convert Timestamp keys to "YYYY-MM-DD" strings
    result_dict = {str(k.date()): float(v) for k, v in prophet_forecast.items()}
    result_id = str(uuid.uuid4())

    # Save to PostgreSQL
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO cigsut_schema.forecast_fiyat (id, results) VALUES (%s, %s)",
        (result_id, json.dumps(result_dict))
    )
    conn.commit()
    cur.close()
    conn.close()

    return {"result_id": result_id}


@app.get("/get_result_fiyat/{result_id}")
async def get_result(result_id: str):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute("SELECT results FROM cigsut_schema.forecast_fiyat WHERE id = %s", (result_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()

    if row:
        return row[0]  # results is already a dict (from JSONB column)
    else:
        return {"error": "ID not found"}
