"""
╔══════════════════════════════════════════════════════════╗
║   INSTALLER — Network Monitor ML                        ║
║   Double-clique ou lance : python INSTALLER_network_ml.py ║
╚══════════════════════════════════════════════════════════╝

Ce script crée AUTOMATIQUEMENT toute la structure du projet
dans le même dossier où il se trouve, puis lance la démo.
"""

import os
import sys
import subprocess
from pathlib import Path

# ─── Dossier de base = là où est cet installeur ─────────────────
BASE = Path(__file__).parent / "network_ml"

# ════════════════════════════════════════════════════════════════
#  CONTENU DES FICHIERS
# ════════════════════════════════════════════════════════════════

FILES = {}

# ── models/__init__.py ──────────────────────────────────────────
FILES["models/__init__.py"] = ""

# ── collector/__init__.py ───────────────────────────────────────
FILES["collector/__init__.py"] = ""

# ── dashboard/__init__.py ───────────────────────────────────────
FILES["dashboard/__init__.py"] = ""

# ── __init__.py ─────────────────────────────────────────────────
FILES["__init__.py"] = ""

# ── models/anomaly_detector.py ──────────────────────────────────
FILES["models/anomaly_detector.py"] = '''"""
Modèle de détection d\'anomalies réseau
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
'''

# ── models/latency_predictor.py ─────────────────────────────────
FILES["models/latency_predictor.py"] = '''"""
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
'''

# ── collector/network_collector.py ──────────────────────────────
FILES["collector/network_collector.py"] = '''"""
Collecteur de métriques réseau en temps réel
Fonctionne sur Windows, Linux et macOS
"""
import time, csv, subprocess, socket, statistics, platform
from datetime import datetime
from pathlib import Path

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

TARGETS          = ["8.8.8.8", "1.1.1.1", "google.com"]
DNS_HOSTS        = ["google.com", "youtube.com", "github.com"]
COLLECT_INTERVAL = 10
DATA_FILE        = Path(__file__).parent.parent / "data" / "network_metrics.csv"
IS_WINDOWS       = platform.system() == "Windows"

def ping(host, count=5):
    try:
        if IS_WINDOWS:
            cmd = ["ping", "-n", str(count), "-w", "2000", host]
        else:
            cmd = ["ping", "-c", str(count), "-W", "2", host]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        output = result.stdout
        latencies = []
        for line in output.split("\\n"):
            # Windows: "Minimum = Xms, Maximum = Xms, Average = Xms"
            if IS_WINDOWS and "Average" in line:
                try:
                    avg = float(line.split("Average = ")[1].replace("ms","").strip())
                    mini = float(line.split("Minimum = ")[1].split("ms")[0].strip())
                    maxi = float(line.split("Maximum = ")[1].split("ms")[0].strip())
                    return {"host":host,"latency_min":mini,"latency_avg":avg,"latency_max":maxi,"packet_loss":_parse_loss(output),"reachable":True}
                except Exception:
                    pass
            # Linux/macOS: "min/avg/max"
            if not IS_WINDOWS and ("min/avg/max" in line or "rtt" in line):
                parts = line.split("=")[-1].strip().split("/")
                if len(parts) >= 3:
                    try:
                        return {"host":host,"latency_min":float(parts[0].strip()),"latency_avg":float(parts[1].strip()),"latency_max":float(parts[2].strip()),"packet_loss":_parse_loss(output),"reachable":True}
                    except ValueError:
                        pass
            if "time=" in line or "temps=" in line:
                try:
                    t = float(line.split("time=")[-1].split("ms")[0].split(" ")[0].strip())
                    latencies.append(t)
                except Exception:
                    pass
        if latencies:
            return {"host":host,"latency_min":min(latencies),"latency_avg":statistics.mean(latencies),"latency_max":max(latencies),"packet_loss":_parse_loss(output),"reachable":True}
        return {"host":host,"latency_min":-1,"latency_avg":-1,"latency_max":-1,"packet_loss":100.0,"reachable":False}
    except Exception:
        return {"host":host,"latency_min":-1,"latency_avg":-1,"latency_max":-1,"packet_loss":100.0,"reachable":False}

def _parse_loss(output):
    for line in output.split("\\n"):
        if "%" in line and ("loss" in line.lower() or "perdu" in line.lower() or "lost" in line.lower()):
            for part in line.replace("("," ").replace(")"," ").split():
                if "%" in part:
                    try: return float(part.replace("%","").replace(",",""))
                    except ValueError: pass
    return 0.0

def measure_dns(hosts):
    times, failures = [], 0
    for host in hosts:
        try:
            start = time.time()
            socket.gethostbyname(host)
            times.append((time.time()-start)*1000)
        except socket.gaierror:
            failures += 1
    return {"dns_avg_ms":round(statistics.mean(times),2) if times else -1,"dns_max_ms":round(max(times),2) if times else -1,"dns_failures":failures}

def get_net_stats():
    if not PSUTIL_AVAILABLE:
        return {"bytes_sent":-1,"bytes_recv":-1,"packets_sent":-1,"packets_recv":-1,"errin":-1,"errout":-1,"dropin":-1,"dropout":-1}
    s = psutil.net_io_counters()
    return {"bytes_sent":s.bytes_sent,"bytes_recv":s.bytes_recv,"packets_sent":s.packets_sent,"packets_recv":s.packets_recv,"errin":s.errin,"errout":s.errout,"dropin":s.dropin,"dropout":s.dropout}

def get_sys_stats():
    if not PSUTIL_AVAILABLE:
        return {"cpu_percent":-1,"ram_percent":-1,"active_connections":-1}
    conns = psutil.net_connections(kind="inet")
    return {"cpu_percent":psutil.cpu_percent(interval=1),"ram_percent":psutil.virtual_memory().percent,"active_connections":sum(1 for c in conns if c.status=="ESTABLISHED")}

def collect_snapshot():
    snap = {"timestamp": datetime.now().isoformat()}
    p1 = ping(TARGETS[0], 4)
    snap["latency_avg_ms"]   = p1["latency_avg"]
    snap["latency_max_ms"]   = p1["latency_max"]
    snap["packet_loss_pct"]  = p1["packet_loss"]
    snap["primary_reachable"] = int(p1["reachable"])
    p2 = ping(TARGETS[1], 3)
    snap["latency_avg_ms_2"] = p2["latency_avg"]
    dns = measure_dns(DNS_HOSTS[:2])
    snap["dns_avg_ms"]   = dns["dns_avg_ms"]
    snap["dns_failures"] = dns["dns_failures"]
    snap.update(get_net_stats())
    snap.update(get_sys_stats())
    return snap

def run_collector(interval=COLLECT_INTERVAL, max_samples=None):
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    first = not DATA_FILE.exists()
    print(f"Collecte demarre — intervalle {interval}s")
    print("Ctrl+C pour arreter\\n")
    try:
        while True:
            snap = collect_snapshot()
            with open(DATA_FILE, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(snap.keys()))
                if first:
                    w.writeheader()
                    first = False
                w.writerow(snap)
            count += 1
            ok  = "OK" if snap["primary_reachable"] else "HORS LIGNE"
            lat = snap["latency_avg_ms"]
            print(f"[{snap[\'timestamp\'][:19]}] {ok} | Latence: {lat:.1f}ms | Perte: {snap[\'packet_loss_pct\']:.0f}% | DNS: {snap[\'dns_avg_ms\']}ms")
            if max_samples and count >= max_samples:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\\nArrete. {count} echantillons sauvegardes.")

if __name__ == "__main__":
    run_collector()
'''

# ── dashboard/app.py ────────────────────────────────────────────
FILES["dashboard/app.py"] = '''"""
Dashboard de surveillance réseau — Streamlit
Lance avec : streamlit run dashboard/app.py
"""
import sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    import streamlit as st
    STREAMLIT_OK = True
except ImportError:
    STREAMLIT_OK = False

from models.anomaly_detector   import load_data, analyze, load_model, train_model, classify_anomaly, get_recommendations
from models.latency_predictor  import predict_next, long_term_analysis

DATA_FILE = Path(__file__).parent.parent / "data" / "network_metrics.csv"

def setup_page():
    st.set_page_config(page_title="Network Monitor ML", page_icon="🌐", layout="wide")
    st.markdown("""<style>
    .alert-critical{background:#3b0000;border-left:4px solid #f00;padding:.7rem;border-radius:6px;margin:.3rem 0}
    .alert-warning {background:#2b1a00;border-left:4px solid #f90;padding:.7rem;border-radius:6px;margin:.3rem 0}
    .alert-ok      {background:#002b00;border-left:4px solid #0f0;padding:.7rem;border-radius:6px;margin:.3rem 0}
    </style>""", unsafe_allow_html=True)

@st.cache_data(ttl=30)
def get_data(minutes=60):
    if not DATA_FILE.exists(): return pd.DataFrame()
    df = load_data(DATA_FILE)
    cutoff = df["timestamp"].max() - timedelta(minutes=minutes)
    return df[df["timestamp"] >= cutoff].copy()

@st.cache_resource
def get_model(n):
    df = load_data(DATA_FILE)
    model = load_model()
    if model is None and len(df) >= 20:
        model = train_model(df)
    return model

def kpi_cards(df):
    last = df.iloc[-1]
    lat  = last.get("latency_avg_ms", 0) or 0
    loss = last.get("packet_loss_pct", 0) or 0
    dns  = last.get("dns_avg_ms", 0) or 0
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Latence moy.",  f"{lat:.1f} ms",  delta=f"{lat - df[\'latency_avg_ms\'].mean():.1f} vs moy.")
    c2.metric("Perte paquets", f"{loss:.1f} %")
    c3.metric("DNS",           f"{dns:.0f} ms")
    c4.metric("Etat", "CRITIQUE" if lat>=300 else "DEGRADE" if lat>=100 else "BON")
    c5.metric("Echantillons",  len(df))

def chart_latency(df):
    try:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["latency_avg_ms"], name="Latence (ms)", line=dict(color="#6366f1",width=2)))
        if "is_anomaly" in df.columns:
            anom = df[df["is_anomaly"]]
            if len(anom)>0:
                fig.add_trace(go.Scatter(x=anom["timestamp"],y=anom["latency_avg_ms"],mode="markers",name="Anomalie",marker=dict(color="red",size=10,symbol="x")))
        fig.add_hline(y=100, line_dash="dash", line_color="orange", annotation_text="Seuil warning")
        fig.add_hline(y=300, line_dash="dash", line_color="red",    annotation_text="Seuil critique")
        fig.update_layout(title="Latence reseau & anomalies", template="plotly_dark", height=350, xaxis_title="Temps", yaxis_title="ms")
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.line_chart(df.set_index("timestamp")[["latency_avg_ms"]])

def chart_loss(df):
    try:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["timestamp"], y=df["packet_loss_pct"], name="Perte %", marker_color="#ef4444"))
        fig.update_layout(title="Perte de paquets (%)", template="plotly_dark", height=260)
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.bar_chart(df.set_index("timestamp")[["packet_loss_pct"]])

def alerts_panel(df):
    st.subheader("Alertes actives")
    recent = df.tail(5)
    found  = False
    for _, row in recent.iterrows():
        if row.get("is_anomaly"):
            found  = True
            atype  = classify_anomaly(row)
            recs   = get_recommendations(atype)
            lat    = row.get("latency_avg_ms",0)
            loss   = row.get("packet_loss_pct",0)
            cls    = "alert-critical" if (lat>300 or loss>20) else "alert-warning"
            icon   = "CRITIQUE" if (lat>300 or loss>20) else "AVERT."
            ts     = str(row["timestamp"])[:19]
            st.markdown(f\'\'\'<div class="{cls}"><b>[{ts}] {icon} — {atype}</b><br>Latence: {lat:.1f}ms | Perte: {loss:.1f}%<br><i>{recs[0]}</i></div>\'\'\', unsafe_allow_html=True)
    if not found:
        st.markdown(\'<div class="alert-ok">Aucune anomalie recente</div>\', unsafe_allow_html=True)

def prediction_panel(df):
    st.subheader("Prediction latence")
    pred = predict_next(df)
    c1,c2,c3 = st.columns(3)
    c1.metric("Actuelle",   f"{pred[\'current_ms\']} ms")
    c2.metric("Predite",    f"{pred[\'predicted_ms\']} ms", delta=f"{pred[\'change_pct\']:+.1f}%")
    c3.metric("Risque",     pred["risk_level"])
    st.info(pred["advice"])
    lt = long_term_analysis(df)
    if lt:
        st.markdown("**Tendances**")
        cols = st.columns(len(lt))
        for i,(period,stats) in enumerate(lt.items()):
            cols[i].metric(f"{period}", f"{stats[\'mean_ms\']} ms", f"p95: {stats[\'p95_ms\']} ms")

def main():
    if not STREAMLIT_OK:
        print("Installez streamlit : pip install streamlit")
        return
    setup_page()
    st.title("Network Monitor ML")
    st.caption(f"Mise a jour : {datetime.now().strftime(\'%H:%M:%S\')}")

    with st.sidebar:
        st.header("Parametres")
        window = st.selectbox("Fenetre", [15,30,60,120,360,1440], index=2, format_func=lambda x: f"{x} min")
        auto   = st.checkbox("Auto-refresh 30s", value=True)
        if st.button("Rafraichir"):
            st.cache_data.clear(); st.rerun()

    if not DATA_FILE.exists():
        st.warning("Aucune donnee. Lance d\'abord : python demo.py")
        return

    df    = get_data(window)
    if len(df)==0: st.warning("Aucune donnee dans cette fenetre."); return
    model = get_model(len(df))
    df    = analyze(df, model)
    kpi_cards(df)
    st.divider()
    col_l, col_r = st.columns([2,1])
    with col_l:
        chart_latency(df)
        chart_loss(df)
    with col_r:
        alerts_panel(df)
        st.divider()
        prediction_panel(df)

    with st.expander("Detail anomalies"):
        cols = ["timestamp","latency_avg_ms","latency_max_ms","packet_loss_pct","dns_avg_ms","anomaly_votes"]
        anom_df = df[df["is_anomaly"]][cols].tail(20)
        st.dataframe(anom_df if len(anom_df)>0 else pd.DataFrame(columns=cols), use_container_width=True)

    if auto:
        import time; time.sleep(30); st.rerun()

if __name__ == "__main__":
    main()
'''

# ── demo.py ─────────────────────────────────────────────────────
FILES["demo.py"] = '''"""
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
    print("\\n[1] Generation des donnees...")
    generate_demo_data(200)
    import pandas as pd
    from models.anomaly_detector  import load_data, analyze, train_model, classify_anomaly, get_recommendations, generate_report
    from models.latency_predictor import predict_next, long_term_analysis, train
    print("\\n[2] Detection d\'anomalies...")
    df = load_data(DATA_FILE)
    print(f"    {len(df)} echantillons charges")
    try:    model = train_model(df)
    except: model = None
    df = analyze(df, model)
    anom = df[df["is_anomaly"]]
    print(f"    Anomalies : {len(anom)} / {len(df)} ({len(anom)/len(df)*100:.1f}%)")
    for _, row in anom.head(3).iterrows():
        atype = classify_anomaly(row)
        print(f"    [{str(row[\'timestamp\'])[:19]}] {atype}")
        print(f"      Latence: {row[\'latency_avg_ms\']:.1f}ms | Perte: {row[\'packet_loss_pct\']:.1f}%")
        print(f"      Conseil: {get_recommendations(atype)[0]}")
    print("\\n[3] Prediction latence...")
    try:    train(df)
    except: pass
    pred = predict_next(df)
    print(f"    Actuelle : {pred[\'current_ms\']} ms")
    print(f"    Predite  : {pred[\'predicted_ms\']} ms ({pred[\'trend\']})")
    print(f"    Risque   : {pred[\'risk_level\']} — {pred[\'advice\']}")
    lt = long_term_analysis(df)
    for p,s in lt.items():
        print(f"    [{p}] moy:{s[\'mean_ms\']}ms max:{s[\'max_ms\']}ms p95:{s[\'p95_ms\']}ms")
    print("\\n[4] Rapport...")
    report = generate_report(df)
    rf = Path(__file__).parent / "data" / "rapport_demo.json"
    with open(rf,"w") as f: json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"    Sauvegarde -> {rf}")
    print(f"    Taux anomalies : {report[\'anomaly_rate_pct\']}% | Latence moy. : {report[\'avg_latency_ms\']}ms")
    print("\\n" + "="*55)
    print("  Prochaines etapes :")
    print("="*55)
    print("  pip install scikit-learn pandas numpy streamlit plotly psutil joblib")
    print("  python network_ml\\\\collector\\\\network_collector.py   <- collecte reelle")
    print("  streamlit run network_ml\\\\dashboard\\\\app.py          <- dashboard")
    print()

if __name__ == "__main__":
    run()
'''

# ════════════════════════════════════════════════════════════════
#  INSTALLATION
# ════════════════════════════════════════════════════════════════

def install():
    print("=" * 55)
    print("  Installation — Network Monitor ML")
    print("=" * 55)

    # 1. Créer les dossiers
    for folder in ["models", "collector", "dashboard", "data"]:
        (BASE / folder).mkdir(parents=True, exist_ok=True)
        print(f"  OK dossier : network_ml/{folder}/")

    # 2. Écrire tous les fichiers
    print()
    for rel_path, content in FILES.items():
        full_path = BASE / rel_path
        full_path.write_text(content, encoding="utf-8")
        print(f"  OK fichier : network_ml/{rel_path}")

    print()
    print("=" * 55)
    print("  Structure creee avec succes !")
    print("=" * 55)

    # 3. Installer les dépendances
    print("\n  Installation des dependances Python...")
    packages = ["scikit-learn", "pandas", "numpy", "joblib", "psutil", "streamlit", "plotly"]
    for pkg in packages:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", pkg, "-q"],
                capture_output=True, text=True
            )
            status = "OK" if result.returncode == 0 else "ECHEC"
            print(f"  {status} {pkg}")
        except Exception as e:
            print(f"  ECHEC {pkg}: {e}")

    # 4. Lancer la démo
    print("\n" + "=" * 55)
    print("  Lancement de la demo...")
    print("=" * 55 + "\n")

    demo_path = BASE / "demo.py"
    result = subprocess.run([sys.executable, str(demo_path)], cwd=str(BASE))

    if result.returncode == 0:
        print("\n" + "=" * 55)
        print("  INSTALLATION REUSSIE !")
        print("=" * 55)
        print(f"\n  Projet installe dans : {BASE}")
        print("\n  Pour lancer le dashboard :")
        print(f"    cd {BASE}")
        print(f"    streamlit run dashboard\\app.py")
        print("\n  Pour la collecte reseau reelle :")
        print(f"    python collector\\network_collector.py")
    else:
        print("\n  La demo a rencontre une erreur.")
        print(f"  Essaie manuellement :")
        print(f"    cd {BASE}")
        print(f"    python demo.py")

    input("\n  Appuie sur Entree pour fermer...")

if __name__ == "__main__":
    install()