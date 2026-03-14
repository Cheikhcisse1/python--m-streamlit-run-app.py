"""
Demo — genere 200 echantillons simules et teste tous les modules
"""
import csv, json, random, math, sys
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

DATA_FILE = Path(__file__).parent / "data" / "network_metrics.csv"

project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

FIELDNAMES = ["timestamp","latency_avg_ms","latency_max_ms","packet_loss_pct","primary_reachable",
              "latency_avg_ms_2","dns_avg_ms","dns_failures","bytes_sent","bytes_recv","packets_sent",
              "packets_recv","errin","errout","dropin","dropout","cpu_percent","ram_percent","active_connections"]

def generate_demo_data(n=200):
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    rows, t = [], datetime.now() - timedelta(minutes=n*10)
    bs, br  = 1_000_000, 2_000_000
    for i in range(n):
        t   += timedelta(minutes=10)
        base = 30 + 20*math.sin(t.hour/24*2*math.pi)
        anom = ""
        if  80 <= i <  90: anom = "congestion"; base += random.uniform(150,350)
        if 140 <= i < 145: anom = "panne";      base += random.uniform(400,800)
        if 160 <= i < 168: anom = "instable";   base += random.uniform(0,200)*random.choice([1,-0.5,2])
        lat  = max(5, base + random.gauss(0,8))
        loss = {"panne":random.uniform(30,80),"instable":random.uniform(5,25),"congestion":random.uniform(0,5)}.get(anom, max(0,random.gauss(0.5,0.3)))
        bs  += random.randint(50_000,500_000);   br += random.randint(100_000,1_000_000)
        rows.append({"timestamp":t.isoformat(),"latency_avg_ms":round(lat,2),"latency_max_ms":round(lat+random.uniform(5,50),2),
            "packet_loss_pct":round(loss,2),"primary_reachable":0 if anom=="panne" and loss>50 else 1,
            "latency_avg_ms_2":round(lat+random.gauss(2,3),2),"dns_avg_ms":round(random.uniform(20,60)+(200 if anom=="panne" else 0),2),
            "dns_failures":2 if anom=="panne" else random.choice([0,0,0,1]),"bytes_sent":bs,"bytes_recv":br,
            "packets_sent":bs//1400,"packets_recv":br//1400,"errin":random.randint(0,3),"errout":random.randint(0,2),
            "dropin":random.randint(0,5),"dropout":random.randint(0,2),"cpu_percent":round(random.uniform(10,80),1),
            "ram_percent":round(random.uniform(30,75),1),"active_connections":random.randint(5,80)})
    with open(DATA_FILE,"w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES); w.writeheader(); w.writerows(rows)
    print(f"OK — {n} echantillons generes dans {DATA_FILE}")

def run():
    print("="*55)
    print("  Network Monitor ML — Demo")
    print("="*55)
    print("\n[1] Generation des donnees...")
    generate_demo_data(200)
    import pandas as pd
    from models.anomaly_detector  import load_data, analyze, train_model, classify_anomaly, get_recommendations, generate_report
    from models.latency_predictor import predict_next, long_term_analysis, train
    print("\n[2] Detection d'anomalies...")
    df = load_data(DATA_FILE)
    print(f"    {len(df)} echantillons charges")
    try:    model = train_model(df)
    except: model = None
    df = analyze(df, model)
    anom = df[df["is_anomaly"]]
    print(f"    Anomalies : {len(anom)} / {len(df)} ({len(anom)/len(df)*100:.1f}%)")
    for _, row in anom.head(3).iterrows():
        atype = classify_anomaly(row)
        print(f"    [{str(row['timestamp'])[:19]}] {atype}")
        print(f"      Latence: {row['latency_avg_ms']:.1f}ms | Perte: {row['packet_loss_pct']:.1f}%")
        print(f"      Conseil: {get_recommendations(atype)[0]}")
    print("\n[3] Prediction latence...")
    try:    train(df)
    except: pass
    pred = predict_next(df)
    print(f"    Actuelle : {pred['current_ms']} ms")
    print(f"    Predite  : {pred['predicted_ms']} ms ({pred['trend']})")
    print(f"    Risque   : {pred['risk_level']} — {pred['advice']}")
    lt = long_term_analysis(df)
    for p,s in lt.items():
        print(f"    [{p}] moy:{s['mean_ms']}ms max:{s['max_ms']}ms p95:{s['p95_ms']}ms")
    print("\n[4] Rapport...")
    report = generate_report(df)
    rf = Path(__file__).parent / "data" / "rapport_demo.json"
    with open(rf,"w") as f: json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"    Sauvegarde -> {rf}")
    print(f"    Taux anomalies : {report['anomaly_rate_pct']}% | Latence moy. : {report['avg_latency_ms']}ms")
    print("\n" + "="*55)
    print("  Prochaines etapes :")
    print("="*55)
    print("  pip install scikit-learn pandas numpy streamlit plotly psutil joblib")
    print("  python network_ml\\collector\\network_collector.py   <- collecte reelle")
    print("  streamlit run network_ml\\dashboard\\app.py          <- dashboard")
    print()

if __name__ == "__main__":
    run()
