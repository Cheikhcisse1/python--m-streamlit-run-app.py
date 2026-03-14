"""
Modèle de détection d'anomalies réseau
Isolation Forest + seuils statistiques adaptatifs
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

DATA_FILE  = Path(__file__).parent.parent / "data" / "network_metrics.csv"
MODEL_FILE = Path(__file__).parent.parent / "data" / "anomaly_model.pkl"

FEATURES = ["latency_avg_ms","latency_max_ms","packet_loss_pct","dns_avg_ms","dns_failures"]

THRESHOLDS = {
    "latency_avg_ms":  {"warning": 100, "critical": 300},
    "latency_max_ms":  {"warning": 200, "critical": 500},
    "packet_loss_pct": {"warning": 5,   "critical": 20},
    "dns_avg_ms":      {"warning": 200, "critical": 500},
    "dns_failures":    {"warning": 1,   "critical": 2},
}

def load_data(filepath: Path = DATA_FILE) -> pd.DataFrame:
    if not filepath.exists():
        raise FileNotFoundError(f"Fichier introuvable : {filepath}")
    df = pd.read_csv(filepath, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.replace(-1, np.nan, inplace=True)
    df[FEATURES] = df[FEATURES].interpolate(method="linear").bfill().fillna(0)
    df["latency_volatility"] = df["latency_avg_ms"].rolling(6).std().fillna(0)
    df["latency_trend"]      = df["latency_avg_ms"].diff(3).fillna(0)
    return df

def train_model(df):
    if not SKLEARN_AVAILABLE:
        return None
    X = df[FEATURES + ["latency_volatility","latency_trend"]].values
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1))
    ])
    model.fit(X)
    joblib.dump(model, MODEL_FILE)
    print(f"Modele entraine -> {MODEL_FILE}")
    return model

def load_model():
    if not SKLEARN_AVAILABLE or not MODEL_FILE.exists():
        return None
    return joblib.load(MODEL_FILE)

def analyze(df, model=None):
    feature_cols = FEATURES + ["latency_volatility","latency_trend"]
    if model is not None and SKLEARN_AVAILABLE:
        X = df[feature_cols].values
        df["anomaly_iforest"] = model.predict(X)
        df["anomaly_score"]   = model.decision_function(X)
        df["is_anomaly_ml"]   = df["anomaly_iforest"] == -1
    else:
        df["is_anomaly_ml"]  = False
        df["anomaly_score"]  = 0.0

    for feat in ["latency_avg_ms","packet_loss_pct"]:
        mu, sigma = df[feat].mean(), df[feat].std()
        df[f"zscore_{feat}"] = (df[feat] - mu) / sigma if sigma > 0 else 0.0

    df["is_anomaly_zscore"]    = (df["zscore_latency_avg_ms"].abs() > 3) | (df["zscore_packet_loss_pct"].abs() > 3)
    df["is_anomaly_threshold"] = (
        (df["latency_avg_ms"]  >= THRESHOLDS["latency_avg_ms"]["warning"]) |
        (df["packet_loss_pct"] >= THRESHOLDS["packet_loss_pct"]["warning"]) |
        (df["dns_failures"]    >= THRESHOLDS["dns_failures"]["warning"])
    )
    df["anomaly_votes"] = df["is_anomaly_ml"].astype(int) + df["is_anomaly_zscore"].astype(int) + df["is_anomaly_threshold"].astype(int)
    df["is_anomaly"]    = df["anomaly_votes"] >= 2
    return df

def classify_anomaly(row) -> str:
    lat      = row.get("latency_avg_ms", 0) or 0
    loss     = row.get("packet_loss_pct", 0) or 0
    dns      = row.get("dns_avg_ms", 0) or 0
    dns_fail = row.get("dns_failures", 0) or 0
    if loss     > 20: return "PERTE_PAQUETS_ELEVEE"
    if dns_fail >= 2: return "PROBLEME_DNS"
    if lat > 300 and loss < 5: return "CONGESTION_RESEAU"
    if lat > 150 and loss > 5: return "LIEN_INSTABLE"
    if dns      > 400: return "DNS_LENT"
    return "ANOMALIE_GENERALE"

def get_recommendations(anomaly_type: str) -> list:
    recs = {
        "PERTE_PAQUETS_ELEVEE": ["Verifier les cables et connexions physiques","Controler la charge du routeur/switch","Analyser les logs du routeur pour erreurs CRC"],
        "PROBLEME_DNS":         ["Changer de DNS : 8.8.8.8 ou 1.1.1.1","Vider le cache DNS","Verifier /etc/resolv.conf ou parametres DNS Windows"],
        "CONGESTION_RESEAU":    ["Identifier les processus consommant la bande passante","Verifier le QoS du routeur","Programmer les telechargements en heures creuses"],
        "LIEN_INSTABLE":        ["Tester la qualite du signal WiFi","Verifier les interferences radio","Passer en filaire si possible"],
        "DNS_LENT":             ["Utiliser 1.1.1.1 ou 9.9.9.9","Activer le cache DNS local"],
    }
    return recs.get(anomaly_type, ["Investiguer les logs reseau","Redemarrer les equipements reseau"])

def generate_report(df) -> dict:
    total     = len(df)
    anomalies = df[df["is_anomaly"]].copy()
    anomalies["type"] = anomalies.apply(classify_anomaly, axis=1)
    report = {
        "generated_at":    datetime.now().isoformat(),
        "total_samples":   total,
        "anomaly_count":   len(anomalies),
        "anomaly_rate_pct": round(len(anomalies)/total*100, 2) if total>0 else 0,
        "avg_latency_ms":  round(df["latency_avg_ms"].mean(), 2),
        "max_latency_ms":  round(df["latency_avg_ms"].max(), 2),
        "avg_packet_loss": round(df["packet_loss_pct"].mean(), 2),
        "anomaly_types":   anomalies["type"].value_counts().to_dict() if len(anomalies)>0 else {},
        "recommendations": []
    }
    for atype in report["anomaly_types"]:
        report["recommendations"].append({"type": atype, "count": report["anomaly_types"][atype], "actions": get_recommendations(atype)})
    return report
