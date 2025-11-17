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

    # Automatically interpolate all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    df = df.rename(columns={"monthlyMilkQtyCountry": "milk_supply"})
    df = df.sort_index()

    # Forecast index (future dates)
    forecast_start = df.index[-1] + pd.DateOffset(months=1)
    forecast_index = pd.date_range(start=forecast_start, periods=periods, freq='MS')

    # --- 2. Prophet-only model ---

    # Treat whole df as "train"
    train = df.copy()

    # Select top 7 additional regressors by correlation (based on train only)
    correlations = train.corr()['milk_supply'].sort_values(ascending=False)
    top_features = correlations[1:8].index.tolist()  # exclude 'milk_supply' itself

    # Keep only features that really exist in df
    safe_features = [f for f in top_features if f in train.columns]

    # Prepare Prophet-compatible dataframe
    df_prophet = train.reset_index().rename(columns={"yearMonth": "ds", "milk_supply": "y"})

    # Define and configure Prophet model
    model_prophet = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    # Add regressors
    for feature in safe_features:
        model_prophet.add_regressor(feature)

    # Fit model
    model_prophet.fit(df_prophet)

    # Build future dataframe for forecasting
    future_dates = pd.DataFrame({"ds": forecast_index})

    # For each regressor, extend with last known values
    for feature in safe_features:
        if len(train) >= periods:
            last_values = train[feature].iloc[-periods:].values
        else:
            last_values = np.repeat(train[feature].iloc[-1], periods)

        future_dates[feature] = last_values

    # Predict
    forecast_prophet = model_prophet.predict(future_dates)
    prophet_forecast = forecast_prophet.set_index("ds")["yhat"]

    # --- 3. Save result to DB exactly as before ---

    # Convert Timestamp keys to string (date only)
    result_dict = {str(k.date()): float(v) for k, v in prophet_forecast.items()}
    result_id = str(uuid.uuid4())

    # Save to PostgreSQL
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
        return row[0]  # JSONB -> dict
    else:
        return {"error": "ID not found"}

