from fastapi import FastAPI, Request
import pandas as pd
import numpy as np
import uuid
import psycopg2
import json
import statsmodels.api as sm
from prophet import Prophet
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler

app = FastAPI()

# =====================================================
# DB CONFIG
# =====================================================
DB_PARAMS = {
    "dbname": "cigsutarztalepdb",
    "user": "cigsutarztalep",
    "password": "C!g$ut@rz.2025**",
    "host": "/var/run/postgresql"
}

# =====================================================
# FIXED ENSEMBLE WEIGHTS (YOURS)
# =====================================================
W_SARIMAX = 0.607
W_PROPHET = 0.347
W_LSTM    = 0.046


@app.post("/forecast_fiyat")
async def forecast_fiyat(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 4))  # quarters

    # =====================================================
    # 1. PREPROCESSING
    # =====================================================
    df = df[df["yearMonth"].notna()]
    df["yearMonth"] = pd.to_datetime(df["yearMonth"])
    df.set_index("yearMonth", inplace=True)

    df.drop(columns=["monthlyMilkQtyAkgida"], inplace=True, errors="ignore")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    df = df.select_dtypes(include=[np.number])
    df = df.rename(columns={"rawMilkRecommPrice": "milk_price"})

    # =====================================================
    # 2. RESAMPLE TO QUARTERLY
    # =====================================================
    df_q = df.resample("Q").mean()

    forecast_index = pd.date_range(
        start=df_q.index[-1] + pd.offsets.QuarterEnd(),
        periods=periods,
        freq="Q"
    )

    target = "milk_price"
    exog_cols = [c for c in df_q.columns if c != target]

    # =====================================================
    # 3. SARIMAX
    # =====================================================
    sarimax_model = sm.tsa.statespace.SARIMAX(
        df_q[target],
        exog=df_q[exog_cols],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 4),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarimax_result = sarimax_model.fit(disp=False)

    future_exog = pd.DataFrame(index=forecast_index)
    for col in exog_cols:
        future_exog[col] = df_q[col].iloc[-periods:].values
#broken        future_exog[col] = np.linspace(recent_vals.mean(), recent_vals.iloc[-1], periods)
    
    sarimax_forecast = sarimax_result.predict(
        start=forecast_index[0],
        end=forecast_index[-1],
        exog=future_exog,
        dynamic=False
    )

    # =====================================================
    # 4. PROPHET
    # =====================================================
    prophet_df = df_q.reset_index().rename(columns={
        "yearMonth": "ds",
        "milk_price": "y"
    })

    model_prophet = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    for col in exog_cols:
        model_prophet.add_regressor(col)

    model_prophet.fit(prophet_df[["ds", "y"] + exog_cols])

    future_prophet = pd.DataFrame({"ds": forecast_index})
    for col in exog_cols:
        future_prophet[col] = df_q[col].iloc[-periods:].values
#broken        future_prophet[col] = np.linspace(recent_vals.mean(), recent_vals.iloc[-1], periods)

    prophet_forecast = (
        model_prophet
        .predict(future_prophet)
        .set_index("ds")["yhat"]
    )

    # =====================================================
    # 5. LSTM
    # =====================================================
    scaler = MinMaxScaler()
    scaler.fit(df_q)

    scaled = scaler.transform(df_q)
    target_idx = df_q.columns.get_loc(target)

    seq_len = min(8, periods)
    
    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i-seq_len:i])
        y.append(scaled[i, target_idx])

    X, y = np.array(X), np.array(y)

    model_lstm = Sequential([
        LSTM(64, input_shape=(seq_len, df_q.shape[1])),
        Dropout(0.3),
        Dense(1)
    ])
    model_lstm.compile(optimizer="adam", loss="mse")
    model_lstm.fit(X, y, epochs=60, batch_size=8, verbose=0)

    last_seq = scaled[-seq_len:]
    lstm_preds = []

    for _ in range(periods):
        pred = model_lstm.predict(last_seq[np.newaxis, :, :], verbose=0)
        temp = np.zeros((1, df_q.shape[1]))
        temp[0, target_idx] = pred[0, 0]
        inv = scaler.inverse_transform(temp)[0, target_idx]
        lstm_preds.append(inv)

        next_row = last_seq[-1].copy()
        next_row[target_idx] = pred[0, 0]
        last_seq = np.vstack([last_seq[1:], next_row])

    lstm_forecast = pd.Series(lstm_preds, index=forecast_index)

    # =====================================================
    # 6. ENSEMBLE
    # =====================================================
    ensemble_forecast = (
        W_SARIMAX * sarimax_forecast
      + W_PROPHET * prophet_forecast
      + W_LSTM    * lstm_forecast
    )

    # =====================================================
    # 7. SAVE TO DB
    # =====================================================
    result_id = str(uuid.uuid4())
    result_dict = {str(k.date()): float(v) for k, v in ensemble_forecast.items()}

    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO cigsut_schema.forecast_fiyat (id, results) VALUES (%s, %s)",
        (result_id, json.dumps(result_dict))
    )
    conn.commit()
    cur.close()
    conn.close()

    return {
        "result_id": result_id
    }


@app.get("/get_result_fiyat/{result_id}")
async def get_result(result_id: str):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(
        "SELECT results FROM cigsut_schema.forecast_fiyat WHERE id = %s",
        (result_id,)
    )
    row = cur.fetchone()
    cur.close()
    conn.close()

    if row:
        return row[0]
    else:
        return {"error": "ID not found"}


