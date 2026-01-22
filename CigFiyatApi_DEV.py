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
# FIXED ENSEMBLE WEIGHTS (NON-EXOG SETUP)
# =====================================================
W_SARIMAX = 0.165
W_PROPHET = 0.567
W_LSTM    = 0.268  # sums to 1.0

@app.post("/forecast_fiyat_DEV")
async def forecast_fiyat(request: Request):
    payload = await request.json()
    df = pd.DataFrame(payload["data"])
    periods = int(payload.get("periods", 4))  # quarters

    # =====================================================
    # 1) PREPROCESSING (same input format as before)
    # =====================================================
    df = df[df["yearMonth"].notna()]
    df["yearMonth"] = pd.to_datetime(df["yearMonth"])
    df.set_index("yearMonth", inplace=True)

    df.drop(columns=["monthlyMilkQtyAkgida"], inplace=True, errors="ignore")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill()

    # Keep only numeric cols + rename target
    df = df.select_dtypes(include=[np.number]).copy()
    df = df.rename(columns={"rawMilkRecommPrice": "milk_price"})
    df = df.sort_index()

    # =====================================================
    # 2) RESAMPLE TO QUARTERLY
    # =====================================================
    df_q = df.resample("Q").mean()

    target = "milk_price"
    if target not in df_q.columns:
        return {"error": f"Target column '{target}' not found after preprocessing."}

    # Forecast index (future quarters)
    forecast_index = pd.date_range(
        start=df_q.index[-1] + pd.offsets.QuarterEnd(),
        periods=periods,
        freq="Q"
    )

    y_train = df_q[target].astype(float)

    # =====================================================
    # 3) SARIMAX (NO EXOG)
    # =====================================================
    sarimax_model = sm.tsa.statespace.SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(0, 1, 0, 4),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarimax_res = sarimax_model.fit(disp=False)

    sarimax_forecast = sarimax_res.forecast(steps=periods)
    sarimax_forecast.index = forecast_index

    # =====================================================
    # 4) PROPHET (NO EXOG)
    # =====================================================
    prophet_df = (
        df_q[[target]]
        .reset_index()
        .rename(columns={"yearMonth": "ds", target: "y"})
    )

    m = Prophet(
        yearly_seasonality=True,   # matches your non-exog Jupyter setup
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.5,
        changepoint_range=0.95
    )
    m.fit(prophet_df[["ds", "y"]])

    future_prophet = pd.DataFrame({"ds": forecast_index})
    prophet_forecast = m.predict(future_prophet).set_index("ds")["yhat"]

    # =====================================================
    # 5) LSTM (NO EXOG, QUARTERLY, UNIVARIATE)
    # =====================================================
    # Fit scaler on full history (production forecast scenario; no test split)
    scaler = MinMaxScaler()
    scaler.fit(df_q[[target]])

    scaled = scaler.transform(df_q[[target]])  # shape (n, 1)

    seq_len = 4  # same as your jupyter
    if len(scaled) <= seq_len:
        # not enough history to form sequences
        lstm_forecast = pd.Series([float(y_train.iloc[-1])] * periods, index=forecast_index)
    else:
        X_train_lstm, y_train_lstm = [], []
        for i in range(seq_len, len(scaled)):
            X_train_lstm.append(scaled[i-seq_len:i, 0])
            y_train_lstm.append(scaled[i, 0])

        X_train_lstm = np.array(X_train_lstm).reshape((-1, seq_len, 1))
        y_train_lstm = np.array(y_train_lstm)

        model_lstm = Sequential([
            LSTM(64, input_shape=(seq_len, 1)),
            Dropout(0.3),
            Dense(1)
        ])
        model_lstm.compile(optimizer="adam", loss="mse")
        model_lstm.fit(X_train_lstm, y_train_lstm, epochs=80, batch_size=8, verbose=0)

        # iterative multi-step forecast
        last_seq = scaled[-seq_len:].reshape((1, seq_len, 1))
        preds = []
        for _ in range(periods):
            pred_scaled = model_lstm.predict(last_seq, verbose=0)[0, 0]
            pred_val = scaler.inverse_transform([[pred_scaled]])[0, 0]
            preds.append(float(pred_val))

            # roll sequence
            new_seq = np.roll(last_seq, shift=-1, axis=1)
            new_seq[0, -1, 0] = pred_scaled
            last_seq = new_seq

        lstm_forecast = pd.Series(preds, index=forecast_index)

    # =====================================================
    # 6) ENSEMBLE
    # =====================================================
    # Align (all should already share forecast_index)
    ensemble_forecast = (
        W_SARIMAX * sarimax_forecast.reindex(forecast_index).astype(float)
      + W_PROPHET * prophet_forecast.reindex(forecast_index).astype(float)
      + W_LSTM    * lstm_forecast.reindex(forecast_index).astype(float)
    )

    # =====================================================
    # 7) SAVE TO DB (same logic)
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

    return {"result_id": result_id}


@app.get("/get_result_fiyat_DEV/{result_id}")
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

