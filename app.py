import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

st.set_page_config(
    page_title="Melbourne Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

/* Force full dark background */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #0a0a0f !important;
    color: #e2e8f0 !important;
}

/* Main content area */
[data-testid="stMainBlockContainer"] {
    background-color: #0a0a0f !important;
    padding-top: 1.5rem !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0f1117 !important;
    border-right: 1px solid #1e2332 !important;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
[data-testid="stSidebar"] label { color: #94a3b8 !important; font-size: 0.8rem !important; font-weight: 500 !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; }

/* Selectbox & slider */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #1a1f2e !important;
    border: 1px solid #2d3748 !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}
[data-testid="stSlider"] [data-testid="stTickBar"] { background: #1e2332 !important; }

/* All text */
h1, h2, h3, h4, p, span, label, div { color: #e2e8f0 !important; }

/* Divider */
hr { border-color: #1e2332 !important; }

/* Metric */
[data-testid="stMetric"] {
    background: #0f1117 !important;
    border: 1px solid #1e2332 !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}

/* Card styles */
.price-card {
    background: linear-gradient(135deg, #0f1117 0%, #141824 100%);
    border: 1px solid #1e2332;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.price-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #38bdf8, #0ea5e9, #0284c7);
}
.price-main {
    font-size: 2.8rem;
    font-weight: 700;
    color: #38bdf8 !important;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.price-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.5rem;
}
.price-range {
    font-size: 0.85rem;
    color: #475569 !important;
    margin-top: 0.75rem;
}

.stat-card {
    background: #0f1117;
    border: 1px solid #1e2332;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.75rem;
}
.stat-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.25rem;
}
.stat-value {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0 !important;
}

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    background: #1e2d3d;
    color: #38bdf8 !important;
    border: 1px solid #1e4060;
    margin: 2px;
}
.badge-up { background: #0d2b1f; color: #34d399 !important; border-color: #064e3b; }
.badge-down { background: #2d1515; color: #f87171 !important; border-color: #7f1d1d; }

.section-title {
    font-size: 0.7rem;
    font-weight: 700;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 1rem;
    margin-top: 0.5rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #1e2332;
}
</style>
""", unsafe_allow_html=True)

# ── Load models ──────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

@st.cache_resource
def load_models():
    models, scaler, feature_cols = {}, None, None
    for name, fname in [("Linear Regression", "linear_model.pkl"),
                        ("Random Forest",     "rf_model.pkl"),
                        ("XGBoost",           "gbm_model.pkl")]:
        p = os.path.join(MODEL_DIR, fname)
        if os.path.exists(p):
            models[name] = joblib.load(p)
    for attr, fname in [("scaler", "scaler.pkl"), ("feature_cols", "feature_cols.pkl")]:
        p = os.path.join(MODEL_DIR, fname)
        if os.path.exists(p):
            if attr == "scaler":   scaler       = joblib.load(p)
            else:                  feature_cols = joblib.load(p)
    return models, scaler, feature_cols

models, scaler, feature_cols = load_models()

if not models:
    st.error("No trained models found. Run `python3 analysis.py` first.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:1.5rem;">
  <div style="font-size:0.7rem;font-weight:700;color:#38bdf8;text-transform:uppercase;letter-spacing:0.15em;margin-bottom:0.3rem;">REAL ESTATE ANALYTICS</div>
  <h1 style="font-size:2rem;font-weight:700;color:#f1f5f9;margin:0;letter-spacing:-0.02em;">Melbourne Housing<br>Price Predictor</h1>
  <p style="color:#475569;font-size:0.88rem;margin-top:0.5rem;">Clayton · Glen Waverley · Yarraville &nbsp;·&nbsp; 150 properties · 3 ML models</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="font-size:1.1rem;font-weight:700;color:#e2e8f0;margin-bottom:1.5rem;padding-bottom:0.75rem;border-bottom:1px solid #1e2332;">⚙️ Property Details</div>', unsafe_allow_html=True)

    suburb     = st.selectbox("Suburb",        ["Clayton", "Glen Waverley", "Yarraville"])
    prop_type  = st.selectbox("Property Type", ["house", "unit", "apartment"])
    rooms      = st.slider("Bedrooms",      1, 7, 3)
    bathrooms  = st.slider("Bathrooms",     1, 5, 2)
    land_size  = st.slider("Land Size (m²)", 0, 1000, 550, step=10,
                            help="Set 0 for apartments with no private land")
    schools    = st.slider("Schools Nearby", 0, 6, 2)
    sale_year  = st.selectbox("Sale Year",   [2025, 2026])
    st.divider()
    model_choice = st.selectbox("🤖 Prediction Model", list(models.keys()))
    st.divider()
    st.markdown('<div style="font-size:0.7rem;color:#334155;text-align:center;">Data: realestate.com.au</div>', unsafe_allow_html=True)

# ── Build input ───────────────────────────────────────────────────────────────
def build_input():
    row = {
        "rooms": rooms, "bathrooms": bathrooms,
        "land_size": land_size, "schools_nearby": schools,
        "sale_year": sale_year,
        "is_recent": 1 if sale_year == 2026 else 0,
        "land_per_room": land_size / (rooms + 1),
        "suburb_Clayton":       1 if suburb == "Clayton" else 0,
        "suburb_Glen Waverley": 1 if suburb == "Glen Waverley" else 0,
        "suburb_Yarraville":    1 if suburb == "Yarraville" else 0,
        "property_type_apartment": 1 if prop_type == "apartment" else 0,
        "property_type_house":     1 if prop_type == "house"     else 0,
        "property_type_unit":      1 if prop_type == "unit"      else 0,
    }
    df = pd.DataFrame([row])
    if feature_cols:
        for c in feature_cols:
            if c not in df.columns: df[c] = 0
        df = df[feature_cols]
    return df

input_df = build_input()
NUM_COLS = ["rooms", "bathrooms", "land_size", "schools_nearby", "land_per_room"]
input_scaled = input_df.copy()
if scaler and feature_cols:
    sc_targets = [c for c in NUM_COLS if c in input_scaled.columns]
    input_scaled[sc_targets] = scaler.transform(input_scaled[sc_targets])

prediction = models[model_choice].predict(input_scaled)[0]
low, high  = prediction * 0.92, prediction * 1.08

BENCHMARKS = {
    "Clayton":       {"median": 1_100_000, "low": 390_000,  "high": 1_960_000},
    "Glen Waverley": {"median": 1_750_000, "low": 450_000,  "high": 2_800_000},
    "Yarraville":    {"median": 1_160_000, "low": 420_000,  "high": 1_920_000},
}
bench   = BENCHMARKS[suburb]
vs_med  = prediction - bench["median"]
vs_sign = "↑" if vs_med > 0 else "↓"

# ── Layout ────────────────────────────────────────────────────────────────────
col_main, col_right = st.columns([3, 2], gap="large")

with col_main:
    # Price card
    st.markdown(f"""
    <div class="price-card">
      <div class="price-label">Estimated Sale Price · {model_choice}</div>
      <div class="price-main">${prediction:,.0f}</div>
      <div class="price-range">Confidence range &nbsp;·&nbsp; ${low:,.0f} — ${high:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # All-model comparison chart
    st.markdown('<div class="section-title">All Model Estimates</div>', unsafe_allow_html=True)

    all_preds = {n: m.predict(input_scaled)[0] for n, m in models.items()}
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')

    names = list(all_preds.keys())
    vals  = list(all_preds.values())
    bar_colors = ['#38bdf8', '#0ea5e9', '#0369a1']

    bars = ax.barh(names, vals, color=bar_colors, height=0.45, edgecolor='none')
    for bar, v in zip(bars, vals):
        ax.text(v + 8000, bar.get_y() + bar.get_height() / 2,
                f'${v:,.0f}', va='center', color='#94a3b8', fontsize=9, fontweight='500')

    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel("Predicted Price (AUD)", color='#334155', fontsize=8)
    ax.tick_params(colors='#64748b', labelsize=9)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_tick_params(which='both', bottom=False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color='#1e2332', linewidth=0.7)
    plt.tight_layout(pad=0.5)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # CV performance table
    cv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv_results.csv")
    if os.path.exists(cv_path):
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">5-Fold Cross-Validation Results</div>', unsafe_allow_html=True)
        cv_df = pd.read_csv(cv_path)
        cv_df["MAE"]  = cv_df["MAE"].apply(lambda x: f"${x:,.0f}")
        cv_df["RMSE"] = cv_df["RMSE"].apply(lambda x: f"${x:,.0f}")
        cv_df["R2"]   = cv_df["R2"].apply(lambda x: f"{x:.3f}")
        st.dataframe(cv_df, use_container_width=True, hide_index=True)

with col_right:
    # Property summary
    st.markdown('<div class="section-title">Property Summary</div>', unsafe_allow_html=True)

    TYPE_ICONS = {"house": "🏠", "unit": "🏢", "apartment": "🏙️"}
    SUBURB_COLOR = {"Clayton": "#38bdf8", "Glen Waverley": "#34d399", "Yarraville": "#fb923c"}

    st.markdown(f"""
    <div class="stat-card">
      <div class="stat-label">Suburb</div>
      <div class="stat-value" style="color:{SUBURB_COLOR[suburb]} !important;">{suburb}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Property Type</div>
      <div class="stat-value">{TYPE_ICONS[prop_type]} {prop_type.capitalize()}</div>
    </div>
    <div style="display:flex;gap:0.75rem;">
      <div class="stat-card" style="flex:1">
        <div class="stat-label">Beds</div>
        <div class="stat-value">🛏 {rooms}</div>
      </div>
      <div class="stat-card" style="flex:1">
        <div class="stat-label">Baths</div>
        <div class="stat-value">🚿 {bathrooms}</div>
      </div>
    </div>
    <div style="display:flex;gap:0.75rem;">
      <div class="stat-card" style="flex:1">
        <div class="stat-label">Land</div>
        <div class="stat-value">{land_size} m²</div>
      </div>
      <div class="stat-card" style="flex:1">
        <div class="stat-label">Schools</div>
        <div class="stat-value">🏫 {schools}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # vs Median
    st.markdown('<div class="section-title" style="margin-top:1rem;">vs Suburb Median</div>', unsafe_allow_html=True)
    badge_class = "badge-up" if vs_med > 0 else "badge-down"
    st.markdown(f"""
    <div class="stat-card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <div>
          <div class="stat-label">Suburb Median</div>
          <div class="stat-value">${bench['median']:,}</div>
        </div>
        <div class="badge {badge_class}">{vs_sign} ${abs(vs_med):,.0f}</div>
      </div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Suburb Price Range</div>
      <div class="stat-value" style="font-size:0.9rem;">${bench['low']:,} — ${bench['high']:,}</div>
    </div>
    """, unsafe_allow_html=True)

    if land_size > 0:
        st.markdown(f"""
        <div class="stat-card">
          <div class="stat-label">Price per m²</div>
          <div class="stat-value" style="color:#38bdf8 !important;">${prediction/land_size:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Feature Importance ────────────────────────────────────────────────────────
st.divider()
fi_path = os.path.join(MODEL_DIR, "feature_importance.pkl")
if os.path.exists(fi_path):
    st.markdown('<div class="section-title">Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    fi = joblib.load(fi_path)
    top_fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10])

    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    fig2.patch.set_facecolor('#0a0a0f')
    ax2.set_facecolor('#0a0a0f')
    names_fi = list(reversed(list(top_fi.keys())))
    vals_fi  = list(reversed(list(top_fi.values())))

    # gradient bars
    cmap = matplotlib.cm.get_cmap('Blues')
    colors_fi = [cmap(0.4 + 0.5 * (i / len(vals_fi))) for i in range(len(vals_fi))]
    bars2 = ax2.barh(names_fi, vals_fi, color=colors_fi, height=0.55, edgecolor='none')
    for bar, v in zip(bars2, vals_fi):
        ax2.text(v + 0.002, bar.get_y() + bar.get_height() / 2,
                 f'{v:.3f}', va='center', color='#64748b', fontsize=8)

    ax2.set_xlabel("Importance Score", color='#334155', fontsize=8)
    ax2.tick_params(colors='#64748b', labelsize=8.5)
    ax2.spines[:].set_visible(False)
    ax2.xaxis.grid(True, color='#1e2332', linewidth=0.7)
    ax2.set_axisbelow(True)
    plt.tight_layout(pad=0.5)
    st.pyplot(fig2, use_container_width=True)
    plt.close()

# ── LLM Comparison ────────────────────────────────────────────────────────────
fold5_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold5_llm_comparison.csv")
if os.path.exists(fold5_path):
    st.divider()
    st.markdown('<div class="section-title">LLM vs ML Models — Fold 5 Comparison</div>', unsafe_allow_html=True)
    f5 = pd.read_csv(fold5_path)
    f5["MAE"]  = f5["MAE"].apply(lambda x: f"${x:,.0f}")
    f5["RMSE"] = f5["RMSE"].apply(lambda x: f"${x:,.0f}")
    f5["R2"]   = f5["R2"].apply(lambda x: f"{x:.3f}")
    st.dataframe(f5, use_container_width=True, hide_index=True)

st.divider()
st.markdown('<div style="text-align:center;font-size:0.72rem;color:#1e293b;padding:0.5rem 0;">Melbourne Housing Price Predictor · realestate.com.au · Clayton · Glen Waverley · Yarraville</div>', unsafe_allow_html=True)
