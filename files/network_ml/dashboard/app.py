"""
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
    c1.metric("Latence moy.",  f"{lat:.1f} ms",  delta=f"{lat - df['latency_avg_ms'].mean():.1f} vs moy.")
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
            st.markdown(f'''<div class="{cls}"><b>[{ts}] {icon} — {atype}</b><br>Latence: {lat:.1f}ms | Perte: {loss:.1f}%<br><i>{recs[0]}</i></div>''', unsafe_allow_html=True)
    if not found:
        st.markdown('<div class="alert-ok">Aucune anomalie recente</div>', unsafe_allow_html=True)

def prediction_panel(df):
    st.subheader("Prediction latence")
    pred = predict_next(df)
    c1,c2,c3 = st.columns(3)
    c1.metric("Actuelle",   f"{pred['current_ms']} ms")
    c2.metric("Predite",    f"{pred['predicted_ms']} ms", delta=f"{pred['change_pct']:+.1f}%")
    c3.metric("Risque",     pred["risk_level"])
    st.info(pred["advice"])
    lt = long_term_analysis(df)
    if lt:
        st.markdown("**Tendances**")
        cols = st.columns(len(lt))
        for i,(period,stats) in enumerate(lt.items()):
            cols[i].metric(f"{period}", f"{stats['mean_ms']} ms", f"p95: {stats['p95_ms']} ms")

def main():
    if not STREAMLIT_OK:
        print("Installez streamlit : pip install streamlit")
        return
    setup_page()
    st.title("Network Monitor ML")
    st.caption(f"Mise a jour : {datetime.now().strftime('%H:%M:%S')}")

    with st.sidebar:
        st.header("Parametres")
        window = st.selectbox("Fenetre", [15,30,60,120,360,1440], index=2, format_func=lambda x: f"{x} min")
        auto   = st.checkbox("Auto-refresh 30s", value=True)
        if st.button("Rafraichir"):
            st.cache_data.clear(); st.rerun()

    if not DATA_FILE.exists():
        st.warning("Aucune donnee. Lance d'abord : python demo.py")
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
