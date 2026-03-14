"""
Script de démonstration — génère des données simulées et teste tous les modules
"""

import csv
import json
import random
import math
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

DATA_FILE = Path(__file__).parent / "data" / "network_metrics.csv"

FIELDNAMES = [
    "timestamp", "latency_avg_ms", "latency_max_ms", "packet_loss_pct",
    "primary_reachable", "latency_avg_ms_2", "dns_avg_ms", "dns_failures",
    "bytes_sent", "bytes_recv", "packets_sent", "packets_recv",
    "errin", "errout", "dropin", "dropout",
    "cpu_percent", "ram_percent", "active_connections"
]


def generate_demo_data(n: int = 200):
    """Génère n échantillons de données réseau simulées avec anomalies réalistes."""
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    t = datetime.now() - timedelta(minutes=n * 10)
    bytes_sent = 1_000_000
    bytes_recv = 2_000_000

    for i in range(n):
        t += timedelta(minutes=10)
        hour = t.hour

        # Latence de base avec variation diurne
        base_lat = 30 + 20 * math.sin(hour / 24 * 2 * math.pi)

        # Injection d'anomalies : congestion, panne, instabilité
        anomaly = ""
        if 80 <= i < 90:
            anomaly = "congestion"
            base_lat += random.uniform(150, 350)
        elif 140 <= i < 145:
            anomaly = "panne"
            base_lat += random.uniform(400, 800)
        elif 160 <= i < 168:
            anomaly = "instable"
            base_lat += random.uniform(0, 200) * random.choice([1, -0.5, 2])

        lat_avg = max(5, base_lat + random.gauss(0, 8))
        lat_max = lat_avg + random.uniform(5, 50)

        packet_loss = 0.0
        if anomaly == "panne":
            packet_loss = random.uniform(30, 80)
        elif anomaly == "instable":
            packet_loss = random.uniform(5, 25)
        elif anomaly == "congestion":
            packet_loss = random.uniform(0, 5)
        else:
            packet_loss = max(0, random.gauss(0.5, 0.3))

        dns_avg  = random.uniform(20, 60) + (200 if anomaly == "panne" else 0)
        dns_fail = 2 if anomaly == "panne" else random.choice([0, 0, 0, 1])

        bytes_sent += random.randint(50_000, 500_000)
        bytes_recv += random.randint(100_000, 1_000_000)

        rows.append({
            "timestamp": t.isoformat(),
            "latency_avg_ms": round(lat_avg, 2),
            "latency_max_ms": round(lat_max, 2),
            "packet_loss_pct": round(packet_loss, 2),
            "primary_reachable": 0 if anomaly == "panne" and packet_loss > 50 else 1,
            "latency_avg_ms_2": round(lat_avg + random.gauss(2, 3), 2),
            "dns_avg_ms": round(dns_avg, 2),
            "dns_failures": dns_fail,
            "bytes_sent": bytes_sent,
            "bytes_recv": bytes_recv,
            "packets_sent": bytes_sent // 1400,
            "packets_recv": bytes_recv // 1400,
            "errin": random.randint(0, 3),
            "errout": random.randint(0, 2),
            "dropin": random.randint(0, 5),
            "dropout": random.randint(0, 2),
            "cpu_percent": round(random.uniform(10, 80), 1),
            "ram_percent": round(random.uniform(30, 75), 1),
            "active_connections": random.randint(5, 80)
        })

    with open(DATA_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ {n} échantillons générés dans {DATA_FILE}")
    return DATA_FILE


def run_full_demo():
    """Lance la démonstration complète du système."""
    print("=" * 60)
    print("  🌐 Network Monitor ML — Démonstration complète")
    print("=" * 60)

    # 1. Génération des données
    print("\n📥 1. Génération des données de démonstration...")
    generate_demo_data(200)

    # 2. Détection d'anomalies
    print("\n🔍 2. Détection d'anomalies...")
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import pandas as pd

    from models.anomaly_detector import load_data, analyze, train_model, classify_anomaly, get_recommendations, generate_report

    df = load_data(DATA_FILE)
    print(f"   {len(df)} échantillons chargés")

    try:
        model = train_model(df)
    except Exception as e:
        print(f"   ⚠️  Sklearn indisponible ({e}) — seuils statistiques uniquement")
        model = None

    df = analyze(df, model)
    anomalies = df[df["is_anomaly"]]
    print(f"   Anomalies détectées : {len(anomalies)} / {len(df)} ({len(anomalies)/len(df)*100:.1f}%)")

    if len(anomalies) > 0:
        print("\n   📋 Top 3 anomalies :")
        for _, row in anomalies.head(3).iterrows():
            atype = classify_anomaly(row)
            recs  = get_recommendations(atype)
            print(f"   [{str(row['timestamp'])[:19]}] {atype}")
            print(f"     Latence: {row['latency_avg_ms']:.1f}ms | Perte: {row['packet_loss_pct']:.1f}%")
            print(f"     💡 {recs[0]}")

    # 3. Prédiction
    print("\n🔮 3. Prédiction de latence...")
    from models.latency_predictor import predict_next, long_term_analysis, train

    try:
        train(df)
    except Exception:
        pass

    pred = predict_next(df)
    print(f"   Latence actuelle : {pred['current_ms']} ms")
    print(f"   Prédiction (+{pred['horizon_samples']} mesures) : {pred['predicted_ms']} ms")
    print(f"   Tendance : {pred['trend']} | Risque : {pred['risk_level']}")
    print(f"   {pred['advice']}")

    lt = long_term_analysis(df)
    print("\n   Tendances long terme :")
    for period, stats in lt.items():
        print(f"   [{period}] moy:{stats['mean_ms']}ms max:{stats['max_ms']}ms p95:{stats['p95_ms']}ms")

    # 4. Rapport
    print("\n📊 4. Génération du rapport...")
    report = generate_report(df)
    report_file = Path(__file__).parent / "data" / "rapport_demo.json"
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"   ✅ Rapport sauvegardé : {report_file}")
    print(f"   Taux d'anomalies : {report['anomaly_rate_pct']}%")
    print(f"   Latence moy. : {report['avg_latency_ms']} ms")

    # 5. Instructions dashboard
    print("\n" + "=" * 60)
    print("  🚀 Prochaines étapes :")
    print("=" * 60)
    print("\n  1. Installer les dépendances :")
    print("     pip install scikit-learn pandas numpy streamlit plotly psutil joblib")
    print("\n  2. Lancer la collecte réseau RÉELLE :")
    print("     python collector/network_collector.py")
    print("\n  3. Lancer le dashboard :")
    print("     streamlit run dashboard/app.py")
    print("\n  4. (Optionnel) Collecte en arrière-plan :")
    print("     nohup python collector/network_collector.py &")
    print("\n  📁 Données dans : data/network_metrics.csv")
    print("  📋 Rapport dans : data/rapport_demo.json")
    print()


if __name__ == "__main__":
    run_full_demo()
