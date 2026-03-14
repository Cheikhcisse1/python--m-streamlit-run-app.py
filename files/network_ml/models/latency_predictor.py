"""
Modèle de prédiction de latence réseau
Régression Ridge + features temporelles glissantes
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

try:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

DATA_FILE  = Path(__file__).parent.parent / "data" / "network_metrics.csv"
MODEL_FILE = Path(__file__).parent.parent / "data" / "latency_predictor.pkl"
HORIZON    = 6
LOOKBACK   = 12

def build_features(df, target_col="latency_avg_ms"):
    df = df.copy()
    df.replace(-1, np.nan, inplace=True)
    df[target_col] = df[target_col].interpolate(method="linear").bfill().fillna(50)
    for w in [3,6,12]:
        df[f"lat_mean_{w}"] = df[target_col].rolling(w).mean()
        df[f"lat_std_{w}"]  = df[target_col].rolling(w).std()
        df[f"lat_max_{w}"]  = df[target_col].rolling(w).max()
    df["lat_diff1"]        = df[target_col].diff(1)
    df["lat_diff3"]        = df[target_col].diff(3)
    df["packet_loss_ma6"]  = df["packet_loss_pct"].rolling(6).mean()
    df["hour"]             = pd.to_datetime(df["timestamp"]).dt.hour
    df["minute"]           = pd.to_datetime(df["timestamp"]).dt.minute
    for lag in range(1, LOOKBACK+1):
        df[f"lag_{lag}"] = df[target_col].shift(lag)
    df["target"] = df[target_col].shift(-HORIZON)
    df.dropna(inplace=True)
    feature_cols = (
        [f"lag_{i}" for i in range(1, LOOKBACK+1)] +
        [f"lat_mean_{w}" for w in [3,6,12]] +
        [f"lat_std_{w}"  for w in [3,6,12]] +
        [f"lat_max_{w}"  for w in [3,6,12]] +
        ["lat_diff1","lat_diff3","packet_loss_ma6","hour","minute"]
    )
    return df[feature_cols].values, df["target"].values, df, feature_cols

def train(df):
    if not SKLEARN_AVAILABLE:
        return None, None, None
    X, y, df_feat, feature_cols = build_features(df)
    if len(X) < 30:
        return None, None, feature_cols
    split = int(len(X)*0.8)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X[:split])
    X_test_s  = scaler.transform(X[split:])
    model = Ridge(alpha=1.0)
    model.fit(X_train_s, y[:split])
    y_pred = model.predict(X_test_s)
    mae  = mean_absolute_error(y[split:], y_pred)
    rmse = mean_squared_error(y[split:], y_pred)**0.5
    print(f"Modele prediction entraine — MAE: {mae:.2f}ms | RMSE: {rmse:.2f}ms")
    joblib.dump({"model": model, "scaler": scaler, "features": feature_cols}, MODEL_FILE)
    return model, scaler, feature_cols

def predict_next(df):
    if not SKLEARN_AVAILABLE:
        return _predict_simple(df)
    if not MODEL_FILE.exists():
        train(df)
    try:
        saved = joblib.load(MODEL_FILE)
        model, scaler, feature_cols = saved["model"], saved["scaler"], saved["features"]
    except Exception:
        return _predict_simple(df)
    _, _, df_feat, _ = build_features(df)
    if len(df_feat) == 0:
        return _predict_simple(df)
    last_row  = df_feat[feature_cols].iloc[-1].values.reshape(1,-1)
    predicted = float(model.predict(scaler.transform(last_row))[0])
    current   = float(df_feat["latency_avg_ms"].iloc[-1])
    trend     = float(df_feat["lat_diff3"].iloc[-1])
    return _build_result(current, predicted, trend)

def _predict_simple(df):
    df = df.copy()
    df.replace(-1, np.nan, inplace=True)
    lat = df["latency_avg_ms"].dropna()
    if len(lat) < 3:
        return {"predicted_ms":50,"current_ms":50,"trend":"stable","risk_level":"unknown","advice":"","change_pct":0,"horizon_samples":HORIZON}
    current   = float(lat.iloc[-1])
    predicted = float(lat.tail(6).mean()) + float(lat.diff(3).iloc[-1] if len(lat)>=4 else 0)*0.5
    return _build_result(current, predicted, lat.diff(3).iloc[-1] if len(lat)>=4 else 0)

def _build_result(current, predicted, trend):
    change_pct = ((predicted - current) / max(current,1)) * 100
    if   predicted > 300: risk, advice = "CRITIQUE", "Degradation severe probable — intervenir maintenant"
    elif predicted > 150: risk, advice = "ELEVE",    "Latence elevee attendue — surveiller de pres"
    elif predicted > 80:  risk, advice = "MODERE",   "Legere degradation possible — aucune action urgente"
    else:                 risk, advice = "FAIBLE",   "Reseau stable prevu"
    trend_label = "hausse" if trend>10 else "baisse" if trend<-10 else "stable"
    return {"current_ms":round(current,2),"predicted_ms":round(predicted,2),"change_pct":round(change_pct,1),"trend":trend_label,"risk_level":risk,"advice":advice,"horizon_samples":HORIZON}

def long_term_analysis(df):
    df = df.copy()
    df.replace(-1, np.nan, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    now, results = df["timestamp"].max(), {}
    for hours, label in [(1,"1h"),(6,"6h"),(24,"24h")]:
        subset = df[df["timestamp"] >= now - timedelta(hours=hours)]
        if len(subset) < 2: continue
        lat = subset["latency_avg_ms"].dropna()
        results[label] = {"mean_ms":round(lat.mean(),2),"max_ms":round(lat.max(),2),"p95_ms":round(lat.quantile(0.95),2),"samples":len(lat)}
    return results
