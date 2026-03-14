"""
Modèle de détection d'anomalies réseau
Utilise Isolation Forest + seuils statistiques adaptatifs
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
    print("⚠️  scikit-learn non installé. Utilisation des seuils statistiques uniquement.")

DATA_FILE = Path(__file__).parent.parent / "data" / "network_metrics.csv"
MODEL_FILE = Path(__file__).parent.parent / "data" / "anomaly_model.pkl"

# Features utilisées pour la détection
FEATURES = [
    "latency_avg_ms",
    "latency_max_ms",
    "packet_loss_pct",
    "dns_avg_ms",
    "dns_failures",
]

# Seuils métier (règles expertes)
THRESHOLDS = {
    "latency_avg_ms":  {"warning": 100,  "critical": 300},
    "latency_max_ms":  {"warning": 200,  "critical": 500},
    "packet_loss_pct": {"warning": 5,    "critical": 20},
    "dns_avg_ms":      {"warning": 200,  "critical": 500},
    "dns_failures":    {"warning": 1,    "critical": 2},
}


# ─── Chargement des données ──────────────────────────────────────

def load_data(filepath: Path = DATA_FILE) -> pd.DataFrame:
    """Charge et prépare les données collectées."""
    if not filepath.exists():
        raise FileNotFoundError(f"Fichier de données introuvable : {filepath}")

    df = pd.read_csv(filepath, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Remplacer les valeurs -1 (erreurs) par NaN puis interpoler
    df.replace(-1, np.nan, inplace=True)
    df[FEATURES] = df[FEATURES].interpolate(method="linear").bfill().fillna(0)

    # Features dérivées (enrichissement)
    df["latency_volatility"] = df["latency_avg_ms"].rolling(6).std().fillna(0)
    df["latency_trend"] = df["latency_avg_ms"].diff(3).fillna(0)

    return df


# ─── Modèle Isolation Forest ─────────────────────────────────────

def train_model(df: pd.DataFrame) -> object:
    """Entraîne le modèle Isolation Forest sur les données historiques."""
    if not SKLEARN_AVAILABLE:
        return None

    feature_cols = FEATURES + ["latency_volatility", "latency_trend"]
    X = df[feature_cols].values

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(
            n_estimators=200,
            contamination=0.05,   # ~5% des données attendues comme anomalies
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X)

    joblib.dump(model, MODEL_FILE)
    print(f"✅ Modèle entraîné et sauvegardé : {MODEL_FILE}")
    return model


def load_model():
    """Charge le modèle sauvegardé."""
    if not SKLEARN_AVAILABLE or not MODEL_FILE.exists():
        return None
    return joblib.load(MODEL_FILE)


# ─── Détection par seuils ────────────────────────────────────────

def check_thresholds(row: dict) -> list:
    """Vérifie les seuils métier pour une mesure donnée."""
    alerts = []
    for metric, levels in THRESHOLDS.items():
        value = row.get(metric, 0)
        if value is None or np.isnan(value):
            continue
        if value >= levels["critical"]:
            alerts.append({
                "metric": metric,
                "value": round(value, 2),
                "level": "CRITICAL",
                "threshold": levels["critical"],
                "message": f"{metric} = {value:.1f} ⚠️  CRITIQUE (seuil: {levels['critical']})"
            })
        elif value >= levels["warning"]:
            alerts.append({
                "metric": metric,
                "value": round(value, 2),
                "level": "WARNING",
                "threshold": levels["warning"],
                "message": f"{metric} = {value:.1f} ⚠️  AVERTISSEMENT (seuil: {levels['warning']})"
            })
    return alerts


# ─── Analyse complète ─────────────────────────────────────────────

def analyze(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """
    Applique la détection d'anomalies sur tout le dataset.
    Retourne le DataFrame enrichi avec colonnes d'anomalies.
    """
    feature_cols = FEATURES + ["latency_volatility", "latency_trend"]

    # 1. Isolation Forest
    if model is not None and SKLEARN_AVAILABLE:
        X = df[feature_cols].values
        df["anomaly_iforest"] = model.predict(X)      # -1 = anomalie, 1 = normal
        df["anomaly_score"]   = model.decision_function(X)  # Plus négatif = plus anormal
        df["is_anomaly_ml"]   = df["anomaly_iforest"] == -1
    else:
        df["is_anomaly_ml"] = False
        df["anomaly_score"] = 0.0

    # 2. Seuils statistiques adaptatifs (z-score)
    for feat in ["latency_avg_ms", "packet_loss_pct"]:
        mu = df[feat].mean()
        sigma = df[feat].std()
        if sigma > 0:
            df[f"zscore_{feat}"] = (df[feat] - mu) / sigma
        else:
            df[f"zscore_{feat}"] = 0.0

    df["is_anomaly_zscore"] = (
        (df["zscore_latency_avg_ms"].abs() > 3) |
        (df["zscore_packet_loss_pct"].abs() > 3)
    )

    # 3. Seuils métier fixes
    df["is_anomaly_threshold"] = (
        (df["latency_avg_ms"] >= THRESHOLDS["latency_avg_ms"]["warning"]) |
        (df["packet_loss_pct"] >= THRESHOLDS["packet_loss_pct"]["warning"]) |
        (df["dns_failures"] >= THRESHOLDS["dns_failures"]["warning"])
    )

    # 4. Score global (vote majoritaire)
    df["anomaly_votes"] = (
        df["is_anomaly_ml"].astype(int) +
        df["is_anomaly_zscore"].astype(int) +
        df["is_anomaly_threshold"].astype(int)
    )
    df["is_anomaly"] = df["anomaly_votes"] >= 2

    return df


def classify_anomaly(row) -> str:
    """Détermine le type probable de panne."""
    lat = row.get("latency_avg_ms", 0) or 0
    loss = row.get("packet_loss_pct", 0) or 0
    dns = row.get("dns_avg_ms", 0) or 0
    dns_fail = row.get("dns_failures", 0) or 0

    if loss > 20:
        return "PERTE_PAQUETS_ÉLEVÉE — possible congestion ou lien dégradé"
    if dns_fail >= 2:
        return "PROBLÈME_DNS — serveur DNS inaccessible ou saturé"
    if lat > 300 and loss < 5:
        return "CONGESTION_RÉSEAU — latence élevée sans perte (goulot d'étranglement)"
    if lat > 150 and loss > 5:
        return "LIEN_INSTABLE — latence + perte combinées"
    if dns > 400:
        return "DNS_LENT — résolution DNS dégradée"
    return "ANOMALIE_GÉNÉRALE"


def get_recommendations(anomaly_type: str) -> list:
    """Retourne des recommandations selon le type d'anomalie."""
    recs = {
        "PERTE_PAQUETS_ÉLEVÉE": [
            "Vérifier les câbles et connexions physiques",
            "Contrôler la charge du routeur/switch",
            "Tester avec un autre protocole (TCP vs UDP)",
            "Analyser les logs du routeur pour erreurs CRC"
        ],
        "PROBLÈME_DNS": [
            "Changer de serveur DNS (ex: 8.8.8.8 ou 1.1.1.1)",
            "Vider le cache DNS : sudo systemd-resolve --flush-caches",
            "Vérifier la configuration /etc/resolv.conf",
            "Tester avec dig ou nslookup"
        ],
        "CONGESTION_RÉSEAU": [
            "Identifier les processus consommant la bande passante (iftop, nethogs)",
            "Vérifier le QoS du routeur",
            "Programmer les téléchargements lourds en heures creuses",
            "Augmenter la capacité ou revoir la topologie réseau"
        ],
        "LIEN_INSTABLE": [
            "Tester la qualité du signal WiFi (iwconfig, wavemon)",
            "Vérifier les interférences radio (canal WiFi)",
            "Passer en filaire si possible",
            "Contacter le FAI si le problème persiste"
        ],
        "DNS_LENT": [
            "Utiliser un DNS plus rapide (1.1.1.1, 9.9.9.9)",
            "Activer le cache DNS local (dnsmasq)",
            "Vérifier la charge serveur DNS d'entreprise"
        ],
    }
    return recs.get(anomaly_type, ["Investiguer les logs réseau", "Redémarrer les équipements réseau"])


# ─── Rapport ─────────────────────────────────────────────────────

def generate_report(df: pd.DataFrame) -> dict:
    """Génère un rapport de synthèse."""
    total = len(df)
    anomalies = df[df["is_anomaly"]].copy()
    anomalies["type"] = anomalies.apply(classify_anomaly, axis=1)

    report = {
        "generated_at": datetime.now().isoformat(),
        "total_samples": total,
        "anomaly_count": len(anomalies),
        "anomaly_rate_pct": round(len(anomalies) / total * 100, 2) if total > 0 else 0,
        "avg_latency_ms": round(df["latency_avg_ms"].mean(), 2),
        "max_latency_ms": round(df["latency_avg_ms"].max(), 2),
        "avg_packet_loss": round(df["packet_loss_pct"].mean(), 2),
        "anomaly_types": anomalies["type"].value_counts().to_dict() if len(anomalies) > 0 else {},
        "recommendations": []
    }

    for atype in report["anomaly_types"]:
        report["recommendations"].append({
            "type": atype,
            "count": report["anomaly_types"][atype],
            "actions": get_recommendations(atype)
        })

    return report


if __name__ == "__main__":
    print("📊 Chargement des données...")
    df = load_data()
    print(f"   {len(df)} échantillons chargés\n")

    print("🤖 Entraînement du modèle...")
    if SKLEARN_AVAILABLE and len(df) >= 20:
        model = train_model(df)
    else:
        model = None
        print("   (Données insuffisantes ou sklearn absent — seuils uniquement)")

    print("🔍 Analyse des anomalies...")
    df = analyze(df, model)

    anomalies = df[df["is_anomaly"]]
    print(f"\n📋 Résultats :")
    print(f"   Total échantillons : {len(df)}")
    print(f"   Anomalies détectées : {len(anomalies)} ({len(anomalies)/len(df)*100:.1f}%)")

    if len(anomalies) > 0:
        print("\n⚠️  Dernières anomalies :")
        for _, row in anomalies.tail(5).iterrows():
            atype = classify_anomaly(row)
            print(f"   [{row['timestamp']}] {atype}")
            print(f"   Latence: {row['latency_avg_ms']:.1f}ms | Perte: {row['packet_loss_pct']:.1f}%")
            print(f"   💡 {get_recommendations(atype)[0]}\n")

    report = generate_report(df)
    report_file = Path(__file__).parent.parent / "data" / "rapport_anomalies.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"✅ Rapport sauvegardé : {report_file}")
