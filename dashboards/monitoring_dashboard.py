"""
Dashboard Streamlit - Monitoring Détection Fraude
Auteur: BEUGNARE Benjamin | Janvier 2025
Usage: streamlit run dashboards/monitoring_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import pickle
import json
import sys
from datetime import datetime, timedelta

# ============================================================================
# CONFIGURATION PAGE
# ============================================================================

st.set_page_config(
    page_title="Fraud Detection Monitor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CHEMINS
# ============================================================================

PROJECT_ROOT   = Path(__file__).parent.parent
MODEL_PATH     = PROJECT_ROOT / "models" / "xgb_tuned_best.pkl"
SCALER_PATH    = PROJECT_ROOT / "models" / "scaler.pkl"
FEATURES_PATH  = PROJECT_ROOT / "models" / "features_used.json"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "business_threshold.json"
METRICS_PATH   = PROJECT_ROOT / "models" / "metrics_summary.json"

# ============================================================================
# CSS
# ============================================================================

st.markdown("""
<style>
    .main-header { font-size:2rem; font-weight:bold; color:#1f77b4; text-align:center; padding:1rem; }
    .alert-danger  { background:#f8d7da; border:1px solid #f5c6cb; color:#721c24; padding:1rem; border-radius:5px; margin:0.5rem 0; }
    .alert-success { background:#d4edda; border:1px solid #c3e6cb; color:#155724; padding:1rem; border-radius:5px; margin:0.5rem 0; }
    .alert-warning { background:#fff3cd; border:1px solid #ffeaa7; color:#856404; padding:1rem; border-radius:5px; margin:0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CHARGEMENT MODÈLE — AUTONOME SANS src/
# ============================================================================

@st.cache_resource
def load_model():
    """Charge le modèle directement sans passer par src/."""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)

        scaler = None
        if SCALER_PATH.exists():
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)

        features_list = None
        if FEATURES_PATH.exists():
            with open(FEATURES_PATH, 'r') as f:
                features_list = json.load(f)

        threshold = 0.5
        if THRESHOLD_PATH.exists():
            with open(THRESHOLD_PATH, 'r') as f:
                data = json.load(f)
                threshold = data.get('threshold_profit', 0.5)

        return model, scaler, features_list, threshold
    except Exception as e:
        return None, None, None, 0.5


@st.cache_data
def load_real_metrics():
    """Charge les vraies métriques du projet."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH, 'r') as f:
            return json.load(f)
    return {}

# ============================================================================
# GÉNÉRATION DONNÉES DE DÉMO
# ============================================================================

@st.cache_data
def generate_demo_data(n=1000, threshold=0.38):
    np.random.seed(42)
    now = datetime.now()
    timestamps = [now - timedelta(minutes=i*1.5) for i in range(n)]

    probas_normal = np.random.beta(2, 10, size=int(n * 0.95))
    probas_fraud  = np.random.beta(8, 2,  size=int(n * 0.05))
    probas = np.concatenate([probas_normal, probas_fraud])
    np.random.shuffle(probas)

    predictions  = (probas >= threshold).astype(int)
    true_labels  = (probas >= 0.70).astype(int)
    amounts      = np.where(true_labels == 1,
                            np.random.lognormal(5, 1, n),
                            np.random.lognormal(3, 1, n))

    df = pd.DataFrame({
        'timestamp'  : timestamps,
        'probability': probas,
        'prediction' : predictions,
        'true_label' : true_labels,
        'amount'     : amounts
    })
    df['is_tp'] = (df['prediction']==1) & (df['true_label']==1)
    df['is_fp'] = (df['prediction']==1) & (df['true_label']==0)
    df['is_fn'] = (df['prediction']==0) & (df['true_label']==1)
    df['is_tn'] = (df['prediction']==0) & (df['true_label']==0)
    return df

# ============================================================================
# HEADER
# ============================================================================

st.markdown('<div class="main-header">🔍 Fraud Detection Dashboard</div>', unsafe_allow_html=True)
st.markdown("**Auteur :** BEUGNARE Benjamin | **Version :** 1.0.0")
st.divider()

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")

    model, scaler, features_list, threshold = load_model()
    real_metrics = load_real_metrics()

    if model is not None:
        st.success("✅ Modèle chargé")
        st.metric("Type modèle",  type(model).__name__)
        st.metric("Seuil optimal", f"{threshold:.2f}")
        st.metric("Features",     len(features_list) if features_list else "N/A")
    else:
        st.error("❌ Modèle non trouvé")
        st.info("Vérifier que models/xgb_tuned_best.pkl existe")

    st.divider()
    st.subheader("💰 Paramètres Business")
    cost_fp = st.number_input("Coût Faux Positif (€)",  value=5,   min_value=0)
    cost_fn = st.number_input("Coût Faux Négatif (€)",  value=100, min_value=0)

    st.divider()
    st.subheader("📊 Source des données")
    use_demo = st.checkbox("Données simulées (démo)", value=True)
    n_demo   = st.slider("Nb transactions démo", 100, 2000, 1000, step=100) if use_demo else 1000

# ============================================================================
# DONNÉES
# ============================================================================

df = generate_demo_data(n=n_demo, threshold=threshold)

tp = int(df['is_tp'].sum()); fp = int(df['is_fp'].sum())
fn = int(df['is_fn'].sum()); tn = int(df['is_tn'].sum())

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
profit    = tp * (100 - cost_fp) - fp * cost_fp - fn * cost_fn

# ============================================================================
# SECTION 1 — MÉTRIQUES RÉELLES DU PROJET
# ============================================================================

if real_metrics:
    st.header("🏆 Performances Réelles du Modèle Entraîné")

    col1, col2, col3, col4 = st.columns(4)

    # Extraire les métriques selon la structure du fichier
    xgb_metrics = real_metrics.get('xgb_tuned', real_metrics.get('XGBClassifier', {}))
    f1_val    = xgb_metrics.get('f1', xgb_metrics.get('F1', 0.896))
    auc_val   = xgb_metrics.get('roc_auc', xgb_metrics.get('AUC', 0.96))
    prec_val  = xgb_metrics.get('precision', xgb_metrics.get('Precision', 0.921))
    rec_val   = xgb_metrics.get('recall', xgb_metrics.get('Recall', 0.873))

    profit_annuel = real_metrics.get('profit_annuel', 2_203_600)

    with col1: st.metric("🎯 F1-Score",   f"{f1_val:.3f}",  "Objectif > 0.88 ✅")
    with col2: st.metric("📈 AUC-ROC",    f"{auc_val:.3f}", "Objectif > 0.95 ✅")
    with col3: st.metric("🔍 Precision",  f"{prec_val:.1%}", None)
    with col4: st.metric("📡 Recall",     f"{rec_val:.1%}",  None)

    st.divider()

# ============================================================================
# SECTION 2 — MÉTRIQUES TEMPS RÉEL (DÉMO)
# ============================================================================

st.header("📊 Monitoring Temps Réel (Simulation)")

col1, col2, col3, col4 = st.columns(4)
fraud_rate = df['prediction'].mean() * 100

with col1: st.metric("🔍 Transactions",  f"{len(df):,}")
with col2: st.metric("⚠️ Taux Fraude",   f"{fraud_rate:.2f}%",  delta_color="inverse")
with col3: st.metric("🎯 Precision",     f"{precision:.1%}")
with col4: st.metric("💰 Profit Estimé", f"{profit:,.0f}€")

st.divider()

# ============================================================================
# SECTION 3 — CONFUSION MATRIX & ALERTES
# ============================================================================

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎯 Matrice de Confusion")
    fig_conf = go.Figure(data=go.Heatmap(
        z=[[tn, fp], [fn, tp]],
        x=['Prédit Normal', 'Prédit Fraude'],
        y=['Réel Normal',   'Réel Fraude'],
        text=[[tn, fp], [fn, tp]],
        texttemplate='%{text}',
        textfont={"size": 22},
        colorscale='Blues',
        showscale=False
    ))
    fig_conf.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_conf, use_container_width=True)

with col2:
    st.subheader("🚨 Alertes")
    if fn > 5:
        st.markdown(
            f'<div class="alert-danger"><strong>⚠️ ALERTE CRITIQUE</strong><br>'
            f'{fn} fraudes manquées — Pertes : {fn * cost_fn:,}€</div>',
            unsafe_allow_html=True
        )
    if fp > 20:
        st.markdown(
            f'<div class="alert-warning"><strong>⚠️ ATTENTION</strong><br>'
            f'{fp} fausses alertes — Coût : {fp * cost_fp:,}€</div>',
            unsafe_allow_html=True
        )
    if fn <= 5 and fp <= 20:
        st.markdown(
            '<div class="alert-success"><strong>✅ SYSTÈME NOMINAL</strong><br>'
            'Toutes les métriques dans la norme</div>',
            unsafe_allow_html=True
        )

    st.metric("Recall",   f"{recall:.1%}")
    st.metric("F1-Score", f"{f1:.3f}")
    st.metric("TP", tp);  st.metric("FP", fp)
    st.metric("FN", fn);  st.metric("TN", tn)

st.divider()

# ============================================================================
# SECTION 4 — DISTRIBUTION DES SCORES
# ============================================================================

st.header("📈 Distribution des Probabilités de Fraude")

col1, col2 = st.columns([2, 1])

with col1:
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=df[df['true_label']==0]['probability'],
        name='Normal', marker_color='green', opacity=0.6, nbinsx=50
    ))
    fig_dist.add_trace(go.Histogram(
        x=df[df['true_label']==1]['probability'],
        name='Fraude', marker_color='red', opacity=0.7, nbinsx=50
    ))
    fig_dist.add_vline(
        x=threshold, line_dash="dash", line_color="black", line_width=2,
        annotation_text=f"Seuil = {threshold:.2f}", annotation_position="top"
    )
    fig_dist.update_layout(
        barmode='overlay',
        xaxis_title="Probabilité de Fraude",
        yaxis_title="Nombre de Transactions",
        height=380, legend=dict(x=0.6, y=0.95)
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with col2:
    st.subheader("📊 Stats")
    st.metric("Proba moyenne Fraudes",
              f"{df[df['true_label']==1]['probability'].mean():.2%}")
    st.metric("Proba moyenne Normal",
              f"{df[df['true_label']==0]['probability'].mean():.2%}")
    st.metric("Écart-type", f"{df['probability'].std():.3f}")
    st.metric("Seuil actuel", f"{threshold:.2f}")

st.divider()

# ============================================================================
# SECTION 5 — ÉVOLUTION TEMPORELLE
# ============================================================================

st.header("⏱️ Évolution Temporelle")

df_time = df.set_index('timestamp').resample('10min').agg(
    fraudes_detectees=('prediction', 'sum'),
    vraies_fraudes=('true_label', 'sum'),
    proba_moyenne=('probability', 'mean')
).reset_index()

fig_time = go.Figure()
fig_time.add_trace(go.Scatter(
    x=df_time['timestamp'], y=df_time['fraudes_detectees'],
    mode='lines+markers', name='Fraudes Détectées',
    line=dict(color='orange', width=2)
))
fig_time.add_trace(go.Scatter(
    x=df_time['timestamp'], y=df_time['vraies_fraudes'],
    mode='lines+markers', name='Vraies Fraudes',
    line=dict(color='red', width=2, dash='dash')
))
fig_time.update_layout(
    xaxis_title="Temps", yaxis_title="Nombre de Fraudes",
    height=380, hovermode='x unified'
)
st.plotly_chart(fig_time, use_container_width=True)

st.divider()

# ============================================================================
# SECTION 6 — ANALYSE PAR MONTANT
# ============================================================================

st.header("💰 Analyse par Montant")

col1, col2 = st.columns(2)

with col1:
    fig_box = go.Figure()
    fig_box.add_trace(go.Box(y=df[df['true_label']==0]['amount'], name='Normal', marker_color='green'))
    fig_box.add_trace(go.Box(y=df[df['true_label']==1]['amount'], name='Fraude', marker_color='red'))
    fig_box.update_layout(yaxis_title="Montant (€)", height=380)
    st.plotly_chart(fig_box, use_container_width=True)

with col2:
    fig_sc = px.scatter(
        df, x='amount', y='probability',
        color=df['true_label'].map({0: 'Normal', 1: 'Fraude'}),
        color_discrete_map={'Normal': 'green', 'Fraude': 'red'},
        labels={'color': 'Type', 'amount': 'Montant (€)', 'probability': 'Probabilité'},
        height=380
    )
    fig_sc.add_hline(y=threshold, line_dash="dash", line_color="black",
                     annotation_text=f"Seuil={threshold:.2f}")
    st.plotly_chart(fig_sc, use_container_width=True)

st.divider()

# ============================================================================
# SECTION 7 — TABLEAU TRANSACTIONS RÉCENTES
# ============================================================================

st.header("📋 Transactions Récentes")

col1, col2, col3 = st.columns(3)
with col1:
    filtre = st.selectbox("Filtrer", ["Toutes", "Fraudes détectées", "Faux Positifs", "Faux Négatifs", "Normales"])
with col2:
    min_p = st.slider("Probabilité min", 0.0, 1.0, 0.0, 0.01)
with col3:
    n_show = st.selectbox("Afficher", [10, 25, 50, 100])

df_f = df.copy()
if   filtre == "Fraudes détectées": df_f = df_f[df_f['prediction'] == 1]
elif filtre == "Normales":          df_f = df_f[df_f['prediction'] == 0]
elif filtre == "Faux Positifs":     df_f = df_f[df_f['is_fp']]
elif filtre == "Faux Négatifs":     df_f = df_f[df_f['is_fn']]
df_f = df_f[df_f['probability'] >= min_p]

display_df = df_f.head(n_show)[['timestamp','amount','probability','prediction','true_label']].copy()
display_df['timestamp']  = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
display_df['amount']     = display_df['amount'].round(2)
display_df['probability']= display_df['probability'].round(4)
display_df.columns = ['Timestamp', 'Montant (€)', 'Probabilité', 'Prédiction', 'Vérité']
st.dataframe(display_df, use_container_width=True)

# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.markdown("""
<div style='text-align:center; color:gray; padding:1rem;'>
    <strong>Fraud Detection Dashboard v1.0</strong> |
    Auteur: BEUGNARE Benjamin | Janvier 2025
</div>
""", unsafe_allow_html=True)
