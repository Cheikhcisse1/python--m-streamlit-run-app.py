"""
Dashboard de surveillance réseau — Streamlit
Lance avec : streamlit run dashboard/app.py
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

# Ajout du chemin parent pour les imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import streamlit as st
    STREAMLIT_OK = True
except ImportError:
    STREAMLIT_OK = False

from models.anomaly_detector import load_data, analyze, load_model, train_model, classify_anomaly, get_recommendations
from models.latency_predictor import predict_next, long_term_analysis

DATA_FILE = Path(__file__).parent.parent / "data" / "network_metrics.csv"

# ─── Config page ─────────────────────────────────────────────────

def setup_page():
    st.set_page_config(
        page_title="🌐 Network Monitor ML",
        page_icon="🌐",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    st.markdown("""
    <style>
    .metric-card { background:#1e1e2e; border-radius:10px; padding:1rem; border:1px solid #313244; }
    .alert-critical { background:#3b0000; border-left:4px solid #f00; padding:0.7rem; border-radius:6px; margin:0.4rem 0; }
    .alert-warning  { background:#2b1a00; border-left:4px solid #f90; padding:0.7rem; border-radius:6px; margin:0.4rem 0; }
    .alert-ok       { background:#002b00; border-left:4px solid #0f0; padding:0.7rem; border-radius:6px; margin:0.4rem 0; }
    </style>
    """, unsafe_allow_html=True)


# ─── Chargement données ───────────────────────────────────────────

@st.cache_data(ttl=30)
def get_data(minutes: int = 60):
    if not DATA_FILE.exists():
        return pd.DataFrame()
    df = load_data(DATA_FILE)
    cutoff = df["timestamp"].max() - timedelta(minutes=minutes)
    return df[df["timestamp"] >= cutoff].copy()


@st.cache_resource
def get_model(df):
    model = load_model()
    if model is None and len(df) >= 20:
        model = train_model(df)
    return model


# ─── Composants UI ───────────────────────────────────────────────

def kpi_cards(df: pd.DataFrame):
    """Cartes KPI en haut du dashboard."""
    last = df.iloc[-1]
    lat  = last.get("latency_avg_ms", 0) or 0
    loss = last.get("packet_loss_pct", 0) or 0
    dns  = last.get("dns_avg_ms", 0) or 0

    col1, col2, col3, col4, col5 = st.columns(5)

    def color(val, warn, crit):
        if val >= crit: return "🔴"
        if val >= warn: return "🟡"
        return "🟢"

    col1.metric("🕒 Latence moy.", f"{lat:.1f} ms",
                delta=f"{lat - df['latency_avg_ms'].mean():.1f} vs moy.")
    col2.metric("📦 Perte paquets", f"{loss:.1f} %",
                delta=None, delta_color="inverse")
    col3.metric("🌐 DNS résolution", f"{dns:.0f} ms")
    col4.metric(f"{color(lat,100,300)} État latence",
                "CRITIQUE" if lat>=300 else "DÉGRADÉ" if lat>=100 else "BON")
    col5.metric("📊 Échantillons", len(df))


def anomaly_timeline(df: pd.DataFrame):
    """Graphique latence + anomalies."""
    try:
        import plotly.graph_objects as go
        fig = go.Figure()

        # Latence
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["latency_avg_ms"],
            name="Latence (ms)", line=dict(color="#6366f1", width=2)
        ))

        # Zones anomalies
        if "is_anomaly" in df.columns:
            anom = df[df["is_anomaly"]]
            if len(anom) > 0:
                fig.add_trace(go.Scatter(
                    x=anom["timestamp"], y=anom["latency_avg_ms"],
                    mode="markers", name="⚠️ Anomalie",
                    marker=dict(color="red", size=10, symbol="x")
                ))

        # Seuils
        fig.add_hline(y=100, line_dash="dash", line_color="orange",
                      annotation_text="Seuil avertissement")
        fig.add_hline(y=300, line_dash="dash", line_color="red",
                      annotation_text="Seuil critique")

        fig.update_layout(
            title="📈 Latence réseau & anomalies détectées",
            xaxis_title="Temps", yaxis_title="Latence (ms)",
            template="plotly_dark", height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.line_chart(df.set_index("timestamp")[["latency_avg_ms"]])


def packet_loss_chart(df: pd.DataFrame):
    """Graphique perte de paquets."""
    try:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df["timestamp"], y=df["packet_loss_pct"],
            name="Perte (%)", marker_color="#ef4444"
        ))
        fig.update_layout(
            title="📦 Perte de paquets (%)",
            xaxis_title="Temps", yaxis_title="Perte (%)",
            template="plotly_dark", height=280
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.bar_chart(df.set_index("timestamp")[["packet_loss_pct"]])


def alerts_panel(df: pd.DataFrame):
    """Panneau d'alertes actives."""
    st.subheader("🚨 Alertes actives")
    recent = df.tail(5)
    found = False
    for _, row in recent.iterrows():
        if row.get("is_anomaly"):
            found = True
            atype = classify_anomaly(row)
            recs  = get_recommendations(atype)
            ts    = str(row["timestamp"])[:19]
            lat   = row.get("latency_avg_ms", 0)
            loss  = row.get("packet_loss_pct", 0)

            level = "critical" if lat > 300 or loss > 20 else "warning"
            cls   = "alert-critical" if level == "critical" else "alert-warning"
            icon  = "🔴" if level == "critical" else "🟡"

            st.markdown(f"""
            <div class="{cls}">
            <strong>{icon} [{ts}] {atype}</strong><br>
            Latence: {lat:.1f}ms | Perte: {loss:.1f}%<br>
            💡 <em>{recs[0]}</em>
            </div>""", unsafe_allow_html=True)

    if not found:
        st.markdown('<div class="alert-ok">✅ Aucune anomalie détectée récemment</div>',
                    unsafe_allow_html=True)


def prediction_panel(df: pd.DataFrame):
    """Panneau de prédiction."""
    st.subheader("🔮 Prédiction latence")
    pred = predict_next(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Latence actuelle", f"{pred['current_ms']} ms")
    col2.metric("Prédiction", f"{pred['predicted_ms']} ms", delta=f"{pred['change_pct']:+.1f}%")
    col3.metric("Risque", pred["risk_level"])

    risk_colors = {"FAIBLE": "🟢", "MODÉRÉ": "🟡", "ÉLEVÉ": "🟠", "CRITIQUE": "🔴", "unknown": "⚪"}
    icon = risk_colors.get(pred["risk_level"], "⚪")
    st.info(f"{icon} {pred['advice']}")

    # Tendances long terme
    lt = long_term_analysis(df)
    if lt:
        st.markdown("**Tendances historiques**")
        cols = st.columns(len(lt))
        for i, (period, stats) in enumerate(lt.items()):
            cols[i].metric(
                f"Dernières {period}",
                f"{stats['mean_ms']} ms moy.",
                f"p95: {stats['p95_ms']} ms"
            )


# ─── Main ─────────────────────────────────────────────────────────

def main():
    if not STREAMLIT_OK:
        print("❌ Streamlit non installé. Installe avec : pip install streamlit")
        return

    setup_page()
    st.title("🌐 Network Monitor — Surveillance ML en temps réel")
    st.caption(f"Dernière mise à jour : {datetime.now().strftime('%H:%M:%S')}")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Paramètres")
        window = st.selectbox("Fenêtre temporelle", [15, 30, 60, 120, 360, 1440],
                              index=2, format_func=lambda x: f"{x} min")
        auto_refresh = st.checkbox("Auto-refresh (30s)", value=True)
        st.markdown("---")
        st.markdown("**Stack utilisée**")
        st.markdown("- Python 3.x\n- scikit-learn\n- Streamlit\n- Plotly")
        st.markdown("---")
        if st.button("🔄 Forcer rafraîchissement"):
            st.cache_data.clear()
            st.rerun()

    if auto_refresh:
        st.empty()  # placeholder pour auto-refresh

    # Chargement données
    if not DATA_FILE.exists():
        st.warning("⚠️ Aucune donnée disponible. Lance d'abord le collecteur :")
        st.code("python collector/network_collector.py")
        return

    df = get_data(window)
    if len(df) == 0:
        st.warning("Aucune donnée dans la fenêtre sélectionnée.")
        return

    # Analyse ML
    model = get_model(df)
    df = analyze(df, model)

    # Layout principal
    kpi_cards(df)
    st.markdown("---")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        anomaly_timeline(df)
        packet_loss_chart(df)
    with col_right:
        alerts_panel(df)
        st.markdown("---")
        prediction_panel(df)

    # Table des dernières anomalies
    with st.expander("📋 Détail des anomalies récentes"):
        anom_df = df[df["is_anomaly"]][["timestamp", "latency_avg_ms", "latency_max_ms",
                                        "packet_loss_pct", "dns_avg_ms", "anomaly_votes"]].tail(20)
        if len(anom_df) > 0:
            st.dataframe(anom_df, use_container_width=True)
        else:
            st.info("Aucune anomalie dans la fenêtre sélectionnée.")

    # Auto-refresh
    if auto_refresh:
        import time
        time.sleep(30)
        st.rerun()


if __name__ == "__main__":
    main()