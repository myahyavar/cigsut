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

@app.post("/forecast_fiyat")
async def forecast_price(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 8))  # default 8 quarters

    # --- 1. Preprocessing (keep structure identical) ---
    df = df[df["yearMonth"].notna()]
    df["yearMonth"] = pd.to_datetime(df["yearMonth"])
    df.set_index("yearMonth", inplace=True)
    df.drop(columns=["monthlyMilkQtyAkgida"], inplace=True, errors="ignore")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    # Keep only numeric cols and rename target
    df = df.select_dtypes(include=[np.number])
    df = df.rename(columns={"rawMilkRecommPrice": "milk_price"})

    # --- 2. Resample to quarterly ---
    df_q = df.resample("Q").mean()

    # Quarterly future index
    forecast_index = pd.date_range(
        start=df_q.index[-1] + pd.offsets.QuarterEnd(),
        periods=periods,
        freq="Q"
    )

    # --- 3. SARIMAX MODEL (REPLACING PROPHET) ---

    train_q = df_q.copy()

    target = "milk_price"
    exog_cols = [col for col in train_q.columns if col != target]  # ALL EXOGS

    y_train = train_q[target]
    X_train = train_q[exog_cols]

    # Build SARIMAX
    sarimax_model = sm.tsa.statespace.SARIMAX(
        y_train,
        exog=X_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 4),   # quarterly seasonality
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    sarimax_result = sarimax_model.fit(disp=False)

    # Build future exogenous values (use last known values)
    future_exog = pd.DataFrame(index=forecast_index)
    for col in exog_cols:
        recent_vals = train_q[col].iloc[-periods:]
    
        start_val = recent_vals.mean()
        end_val   = recent_vals.iloc[-1]

        future_exog[col] = np.linspace(start_val, end_val, periods)

    # Forecast
    sarimax_forecast = sarimax_result.predict(
        start=forecast_index[0],
        end=forecast_index[-1],
        exog=future_exog,
        dynamic=False
    )

    # --- 4. Save to DB (unchanged) ---
    result_dict = {str(k.date()): float(v) for k, v in sarimax_forecast.items()}
    result_id = str(uuid.uuid4())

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
        return row[0]
    else:
        return {"error": "ID not found"}

