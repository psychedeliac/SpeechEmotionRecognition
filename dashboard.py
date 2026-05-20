import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
import librosa
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import tempfile
import soundfile as sf

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from models.hybrid_tier2 import HybridTier2

# ── constants ─────────────────────────────────────────────────────────────────
EMOTION_LABELS = {
    0: "Neutral/Calm",
    1: "Happy",
    2: "Sad",
    3: "Angry",
    4: "Fearful",
    5: "Disgust",
    6: "Surprised",
}

EMOTION_COLORS = {
    0: "#7B8CDE",
    1: "#F9C74F",
    2: "#577590",
    3: "#F94144",
    4: "#9D4EDD",
    5: "#43AA8B",
    6: "#F8961E",
}

EMOTION_EMOJIS = {
    0: "😐", 1: "😄", 2: "😢", 3: "😠",
    4: "😨", 5: "🤢", 6: "😲",
}

MODEL_PATH = os.path.join(ROOT, "best_model_trial22.pt")
STATS_PATH = os.path.join(ROOT, "normalization_stats.pt")
OPTUNA_PATH   = os.path.join(ROOT, "optuna_all_trials.json")
HIST_OPTUNA   = os.path.join(ROOT, "training_history_optuna.json")
HIST_TIER2    = os.path.join(ROOT, "training_history_tier2.json")
HIST_TRIAL22  = os.path.join(ROOT, "training_history_trial22.json")

SR = 22050
TARGET_LEN = SR * 3   # 3 seconds

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SER Dashboard · RAVDESS",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
    color: #e0e0e0;
}

/* sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12122a 0%, #1a1a3e 100%);
    border-right: 1px solid rgba(123,140,222,0.2);
}

/* metric cards */
.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(123,140,222,0.3);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(123,140,222,0.25);
}
.metric-value {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #7B8CDE, #9D4EDD);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.metric-label {
    font-size: 0.8rem;
    color: #8888aa;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 6px;
}

/* emotion result card */
.emotion-result {
    background: rgba(255,255,255,0.06);
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.1);
}
.emotion-emoji  { font-size: 5rem; line-height: 1; }
.emotion-name   { font-size: 2rem; font-weight: 700; margin-top: 12px; }
.emotion-conf   { font-size: 1rem; color: #aaa; margin-top: 4px; }

/* section headers */
.section-header {
    font-size: 1.3rem;
    font-weight: 600;
    color: #a0a8f0;
    border-bottom: 1px solid rgba(123,140,222,0.3);
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* upload zone */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(123,140,222,0.4) !important;
    border-radius: 12px;
    padding: 8px;
}

/* tabs */
button[data-baseweb="tab"] {
    color: #8888aa !important;
    font-weight: 500 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #7B8CDE !important;
    border-bottom: 2px solid #7B8CDE !important;
}
</style>
""", unsafe_allow_html=True)

# ── cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridTier2(num_classes=7, lstm_hidden_size=64, dropout_rate=0.2)  # Trial 22
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device

@st.cache_resource(show_spinner=False)
def load_stats():
    return torch.load(STATS_PATH, map_location="cpu")

@st.cache_data(show_spinner=False)
def load_optuna():
    with open(OPTUNA_PATH) as f:
        return json.load(f)

@st.cache_data(show_spinner=False)
def load_histories():
    histories = {}
    if os.path.exists(HIST_TIER2):
        with open(HIST_TIER2) as f:
            histories["tier2"] = json.load(f)
    if os.path.exists(HIST_OPTUNA):
        with open(HIST_OPTUNA) as f:
            histories["optuna_meta"] = json.load(f)
    # Trial 22 — the deployed model's own training history
    if os.path.exists(HIST_TRIAL22):
        with open(HIST_TRIAL22) as f:
            histories["trial22"] = json.load(f)
    return histories

# ── inference helpers ─────────────────────────────────────────────────────────
def preprocess_audio(y, stats):
    y, _ = librosa.effects.trim(y, top_db=20)
    if len(y) < TARGET_LEN:
        y = np.pad(y, (0, TARGET_LEN - len(y)))
    else:
        y = y[:TARGET_LEN]
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40)
    mfcc_t = torch.tensor(mfcc, dtype=torch.float32)
    mean_m = stats['mean_mfcc']
    std_m  = stats['std_mfcc']
    mfcc_t = (mfcc_t - mean_m) / (std_m + 1e-8)
    return mfcc_t.unsqueeze(0), y  # (1, 40, T), raw waveform

def predict(model, device, mfcc_t):
    with torch.no_grad():
        out = model(mfcc_t.to(device))
        probs = F.softmax(out, dim=1).squeeze().cpu().numpy()
    pred = int(np.argmax(probs))
    return pred, probs

# ── chart helpers ─────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    font=dict(color="#c0c0d0", family="Inter"),
    margin=dict(l=0, r=0, t=30, b=0),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)"),
)

def prob_bar_chart(probs):
    labels = [f"{EMOTION_EMOJIS[i]} {EMOTION_LABELS[i]}" for i in range(7)]
    colors = [EMOTION_COLORS[i] for i in range(7)]
    fig = go.Figure(go.Bar(
        x=probs * 100,
        y=labels,
        orientation='h',
        marker=dict(color=colors, opacity=0.85,
                    line=dict(color="rgba(255,255,255,0.1)", width=1)),
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="auto",
    ))
    fig.update_layout(**PLOT_LAYOUT, title="Confidence per Emotion",
                      xaxis_title="Confidence (%)", height=320)
    fig.update_xaxes(range=[0, 100])
    return fig

def waveform_chart(y):
    t = np.linspace(0, len(y)/SR, len(y))
    # downsample for display
    step = max(1, len(y)//4000)
    fig = go.Figure(go.Scatter(
        x=t[::step], y=y[::step],
        mode='lines', line=dict(color="#7B8CDE", width=1),
        fill='tozeroy', fillcolor='rgba(123,140,222,0.1)'
    ))
    fig.update_layout(**PLOT_LAYOUT, title="Waveform",
                      xaxis_title="Time (s)", yaxis_title="Amplitude", height=200)
    return fig

def mfcc_chart(y):
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40)
    fig = px.imshow(
        mfcc, aspect='auto', origin='lower',
        color_continuous_scale='Plasma',
        labels=dict(x="Frame", y="MFCC Coefficient", color="Value"),
        title="MFCC Heatmap"
    )
    fig.update_layout(**PLOT_LAYOUT, height=240,
                      coloraxis_colorbar=dict(thickness=12))
    return fig

def loss_curve_chart(hist):
    epochs = list(range(1, len(hist["train_loss"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=hist["train_loss"],
                             mode='lines+markers', name='Train Loss',
                             line=dict(color="#7B8CDE", width=2),
                             marker=dict(size=4)))
    if "val_loss" in hist:
        fig.add_trace(go.Scatter(x=epochs, y=hist["val_loss"],
                                 mode='lines+markers', name='Val Loss',
                                 line=dict(color="#F9C74F", width=2, dash='dash'),
                                 marker=dict(size=4)))
    fig.update_layout(**PLOT_LAYOUT, title="Training Loss Curve",
                      xaxis_title="Epoch", yaxis_title="Loss",
                      legend=dict(bgcolor="rgba(0,0,0,0)"), height=320)
    return fig

def optuna_scatter(trials_data):
    nums, vals, states = [], [], []
    for t in trials_data:
        nums.append(t["number"])
        vals.append(t["best_val_acc"])
        states.append(t["state"])
    # Trial 22 gets a special deployed colour
    colors = []
    for n, s in zip(nums, states):
        if n == 22:
            colors.append("#F8961E")   # orange = deployed
        elif s == "COMPLETE":
            colors.append("#43AA8B")   # green = complete
        else:
            colors.append("#F94144")   # red = pruned
    fig = go.Figure(go.Scatter(
        x=nums, y=vals, mode='markers+lines',
        marker=dict(color=colors, size=10, line=dict(color="white", width=1)),
        line=dict(color="rgba(123,140,222,0.3)", width=1),
        text=[f"Trial {n}<br>Acc: {v:.2f}%<br>{s}" for n, v, s in zip(nums, vals, states)],
        hoverinfo="text"
    ))
    # Mark Trial 22 — deployed model
    t22 = next((t for t in trials_data if t["number"] == 22), None)
    if t22:
        fig.add_annotation(
            x=22, y=t22["best_val_acc"],
            text="🚀 Best Model",
            showarrow=True, arrowhead=2,
            font=dict(color="#F8961E", size=11),
            arrowcolor="#F8961E",
            ax=-50, ay=-35
        )
    fig.update_layout(**PLOT_LAYOUT,
                      title="Optuna Trial Accuracy  (🟢 Complete · 🔴 Pruned · 🟠 Deployed)",
                      xaxis_title="Trial #", yaxis_title="Val Accuracy (%)",
                      height=340)
    return fig

def param_parallel(trials_data):
    complete = [t for t in trials_data if t["state"] == "COMPLETE"]
    lrs = [t["params"]["lr"] for t in complete]
    dos = [t["params"]["dropout_rate"] for t in complete]
    lss = [t["params"]["lstm_hidden_size"] for t in complete]
    bss = [t["params"]["batch_size"] for t in complete]
    accs = [t["best_val_acc"] for t in complete]

    fig = go.Figure(go.Parcoords(
        line=dict(color=accs, colorscale="Viridis", showscale=True,
                  colorbar=dict(title="Val Acc %", thickness=12)),
        dimensions=[
            dict(label="LR", values=lrs, range=[min(lrs), max(lrs)]),
            dict(label="Dropout", values=dos, range=[0, 0.7]),
            dict(label="LSTM Size", values=lss, range=[64, 256],
                 tickvals=[64, 128, 256]),
            dict(label="Batch Size", values=bss, range=[16, 64],
                 tickvals=[16, 32, 64]),
            dict(label="Val Acc %", values=accs),
        ]
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c0c0d0", family="Inter"),
                      height=340, margin=dict(l=60, r=60, t=30, b=0),
                      title="Hyperparameter Parallel Coordinates (Completed Trials)")
    return fig

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎙️ SER Dashboard")
    st.markdown("**Model:** Hybrid CNN + BiLSTM + Attention")
    st.markdown("**Dataset:** RAVDESS (24 actors)")
    st.markdown("**Tuning:** Optuna (25 trials)")
    st.divider()
    st.markdown("### Best Hyperparameters")
    st.markdown("""
| Parameter | Value |
|-----------|-------|
| LR | 0.001227 |
| Dropout | 0.20 |
| LSTM Size | 64 |
| Batch Size | 16 |
""")
    st.divider()
    st.markdown("### Model Performance")
    st.markdown("""
| Metric | Score |
|--------|-------|
| Val Accuracy | 65.42% |
| Test Accuracy | 63.15% |
| Weighted F1 | 0.6284 |
| UAR | 0.6315 |
""")
    st.divider()
    st.caption("Built with Streamlit · PyTorch · Librosa")

# ── load resources ────────────────────────────────────────────────────────────
with st.spinner("Loading model…"):
    model, device = load_model()
    stats = load_stats()

optuna_data = load_optuna()
histories   = load_histories()

# ── header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 24px 0 8px 0;'>
  <h1 style='font-size:2.6rem; font-weight:800;
             background:linear-gradient(90deg,#7B8CDE,#9D4EDD,#F9C74F);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;
             margin:0;'>
    🎙️ Speech Emotion Recognition
  </h1>
  <p style='color:#8888aa; margin-top:6px; font-size:1rem;'>
    Hybrid CNN + BiLSTM + Attention &nbsp;·&nbsp; RAVDESS-only &nbsp;·&nbsp; Trial 22 (Best Generalisation)
  </p>
</div>
""", unsafe_allow_html=True)

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
cards = [
    (k1, "65.42%", "Best Val Accuracy"),
    (k2, "63.15%", "Test Accuracy"),
    (k3, "0.6284", "Weighted F1"),
    (k4, "0.6315", "UAR"),
]
for col, val, label in cards:
    col.markdown(f"""
    <div class='metric-card'>
      <div class='metric-value'>{val}</div>
      <div class='metric-label'>{label}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Inference Section ────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Upload a WAV / MP3 file for emotion prediction</div>",
            unsafe_allow_html=True)

upload_col, result_col = st.columns([1, 1], gap="large")

with upload_col:
    uploaded = st.file_uploader(
        "Drop your audio file here",
        type=["wav", "mp3", "ogg", "flac"],
        label_visibility="collapsed"
    )

    if uploaded:
        # save to temp file
        suffix = os.path.splitext(uploaded.name)[-1]
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.audio(tmp_path)

        with st.spinner("Analysing audio…"):
            y, _ = librosa.load(tmp_path, sr=SR, mono=True)
            mfcc_t, y_proc = preprocess_audio(y, stats)
            pred, probs = predict(model, device, mfcc_t)

        # waveform + mfcc
        st.plotly_chart(waveform_chart(y_proc), use_container_width=True)
        st.plotly_chart(mfcc_chart(y_proc), use_container_width=True)

with result_col:
    if uploaded:
        emotion_color = EMOTION_COLORS[pred]
        st.markdown(f"""
        <div class='emotion-result' style='border-color:{emotion_color}44;'>
          <div class='emotion-emoji'>{EMOTION_EMOJIS[pred]}</div>
          <div class='emotion-name' style='color:{emotion_color};'>
            {EMOTION_LABELS[pred]}
          </div>
          <div class='emotion-conf'>Confidence: {probs[pred]*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(prob_bar_chart(probs), use_container_width=True)
    else:
        st.markdown("""
        <div style='border:2px dashed rgba(123,140,222,0.3); border-radius:16px;
                    height:400px; display:flex; align-items:center;
                    justify-content:center; flex-direction:column; color:#555577;'>
          <div style='font-size:3rem;'>🎵</div>
          <div style='margin-top:12px; font-size:1rem;'>
            Upload an audio file to see the prediction
          </div>
        </div>
        """, unsafe_allow_html=True)
