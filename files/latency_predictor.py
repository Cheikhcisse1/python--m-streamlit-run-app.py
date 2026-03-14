"""
Modèle de prédiction de latence réseau
Utilise des moyennes mobiles + régression pour anticiper la dégradation
(version sans dépendances lourdes, extensible vers LSTM/Prophet)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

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

HORIZON = 6      # Prédire N pas de temps en avance
LOOKBACK = 12    # Utiliser les N dernières mesures comme features


# ─── Feature engineering ─────────────────────────────────────────

def build_features(df: pd.DataFrame, target_col: str = "latency_avg_ms") -> tuple:
    """
    Construit les features de séries temporelles avec fenêtre glissante.
    Retourne X (features) et y (cibles).
    """
    df = df.copy()
    df.replace(-1, np.nan, inplace=True)
    df[target_col] = df[target_col].interpolate(method="linear").bfill().fillna(50)

    # Statistiques glissantes
    for w in [3, 6, 12]:
        df[f"lat_mean_{w}"] = df[target_col].rolling(w).mean()
        df[f"lat_std_{w}"]  = df[target_col].rolling(w).std()
        df[f"lat_max_{w}"]  = df[target_col].rolling(w).max()

    df["lat_diff1"] = df[target_col].diff(1)
    df["lat_diff3"] = df[target_col].diff(3)
    df["packet_loss_ma6"] = df["packet_loss_pct"].rolling(6).mean()
    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    df["minute"] = pd.to_datetime(df["timestamp"]).dt.minute

    # Lags
    for lag in range(1, LOOKBACK + 1):
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    # Cible future
    df["target"] = df[target_col].shift(-HORIZON)

    df.dropna(inplace=True)

    feature_cols = (
        [f"lag_{i}" for i in range(1, LOOKBACK + 1)] +
        [f"lat_mean_{w}" for w in [3, 6, 12]] +
        [f"lat_std_{w}"  for w in [3, 6, 12]] +
        [f"lat_max_{w}"  for w in [3, 6, 12]] +
        ["lat_diff1", "lat_diff3", "packet_loss_ma6", "hour", "minute"]
    )

    X = df[feature_cols].values
    y = df["target"].values
    return X, y, df, feature_cols


# ─── Entraînement ────────────────────────────────────────────────

def train(df: pd.DataFrame):
    """Entraîne le modèle de prédiction de latence."""
    if not SKLEARN_AVAILABLE:
        print("⚠️  scikit-learn requis pour l'entraînement.")
        return None, None, None

    X, y, df_feat, feature_cols = build_features(df)

    if len(X) < 30:
        print("⚠️  Données insuffisantes pour l'entraînement (min 30 points).")
        return None, None, feature_cols

    # Split temporel (80/20, pas de shuffle sur séries temporelles)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5

    print(f"✅ Modèle entraîné — MAE: {mae:.2f}ms | RMSE: {rmse:.2f}ms")

    joblib.dump({"model": model, "scaler": scaler, "features": feature_cols}, MODEL_FILE)
    print(f"   Sauvegardé : {MODEL_FILE}")
    return model, scaler, feature_cols


# ─── Prédiction ──────────────────────────────────────────────────

def predict_next(df: pd.DataFrame) -> dict:
    """Prédit la latence pour les prochaines mesures."""
    if not SKLEARN_AVAILABLE:
        return _predict_simple(df)

    if not MODEL_FILE.exists():
        print("⚠️  Modèle absent, entraînement en cours...")
        train(df)

    try:
        saved = joblib.load(MODEL_FILE)
        model, scaler, feature_cols = saved["model"], saved["scaler"], saved["features"]
    except Exception:
        return _predict_simple(df)

    _, _, df_feat, _ = build_features(df)
    if len(df_feat) == 0:
        return _predict_simple(df)

    last_row = df_feat[feature_cols].iloc[-1].values.reshape(1, -1)
    last_row_s = scaler.transform(last_row)
    predicted = float(model.predict(last_row_s)[0])

    current = float(df_feat["latency_avg_ms"].iloc[-1])
    trend = float(df_feat["lat_diff3"].iloc[-1])

    return _build_prediction_result(current, predicted, trend)


def _predict_simple(df: pd.DataFrame) -> dict:
    """Prédiction simple par moyenne mobile (fallback sans sklearn)."""
    df = df.copy()
    df.replace(-1, np.nan, inplace=True)
    lat = df["latency_avg_ms"].dropna()

    if len(lat) < 3:
        return {"predicted_ms": 50, "current_ms": 50, "trend": "stable", "risk": "unknown"}

    current = float(lat.iloc[-1])
    ma6 = float(lat.tail(6).mean())
    trend = float(lat.diff(3).iloc[-1]) if len(lat) >= 4 else 0

    predicted = ma6 + trend * 0.5
    return _build_prediction_result(current, predicted, trend)


def _build_prediction_result(current: float, predicted: float, trend: float) -> dict:
    """Construit le résultat de prédiction avec évaluation du risque."""
    change_pct = ((predicted - current) / max(current, 1)) * 100

    if predicted > 300:
        risk = "CRITIQUE"
        advice = "⚠️  Dégradation sévère probable — intervenir maintenant"
    elif predicted > 150:
        risk = "ÉLEVÉ"
        advice = "⚠️  Latence élevée attendue — surveiller de près"
    elif predicted > 80:
        risk = "MODÉRÉ"
        advice = "ℹ️  Légère dégradation possible — aucune action urgente"
    else:
        risk = "FAIBLE"
        advice = "✅  Réseau stable prévu"

    if trend > 10:
        trend_label = "↑ hausse"
    elif trend < -10:
        trend_label = "↓ baisse"
    else:
        trend_label = "→ stable"

    return {
        "current_ms": round(current, 2),
        "predicted_ms": round(predicted, 2),
        "change_pct": round(change_pct, 1),
        "trend": trend_label,
        "risk_level": risk,
        "advice": advice,
        "horizon_samples": HORIZON
    }


# ─── Analyse tendance long terme ─────────────────────────────────

def long_term_analysis(df: pd.DataFrame) -> dict:
    """Analyse les tendances sur les dernières heures."""
    df = df.copy()
    df.replace(-1, np.nan, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    now = df["timestamp"].max()
    results = {}

    for hours, label in [(1, "1h"), (6, "6h"), (24, "24h")]:
        cutoff = now - timedelta(hours=hours)
        subset = df[df["timestamp"] >= cutoff]
        if len(subset) < 2:
            continue
        lat = subset["latency_avg_ms"].dropna()
        results[label] = {
            "mean_ms": round(lat.mean(), 2),
            "max_ms": round(lat.max(), 2),
            "p95_ms": round(lat.quantile(0.95), 2),
            "samples": len(lat)
        }

    return results


if __name__ == "__main__":
    from pathlib import Path
    print("📈 Chargement des données...")
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    print(f"   {len(df)} échantillons\n")

    print("🤖 Entraînement modèle de prédiction...")
    if SKLEARN_AVAILABLE and len(df) >= 30:
        train(df)
    else:
        print("   (Données insuffisantes — mode simplifié)")

    print("\n🔮 Prédiction prochaine latence...")
    pred = predict_next(df)
    print(f"   Latence actuelle : {pred['current_ms']} ms")
    print(f"   Latence prédite  : {pred['predicted_ms']} ms ({pred['trend']})")
    print(f"   Risque           : {pred['risk_level']}")
    print(f"   Conseil          : {pred['advice']}")

    print("\n📊 Analyse tendances long terme...")
    lt = long_term_analysis(df)
    for period, stats in lt.items():
        print(f"   Dernières {period} — moy: {stats['mean_ms']}ms | max: {stats['max_ms']}ms | p95: {stats['p95_ms']}ms")
