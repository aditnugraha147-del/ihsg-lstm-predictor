"""
IHSG LSTM Stock Predictor — Streamlit Dashboard
Jalankan: streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta, date

import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IHSG LSTM Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

  .main { background-color: #060a10; }
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #0c1220;
    border: 1px solid #1a2540;
    border-radius: 12px;
    padding: 16px 20px;
  }
  [data-testid="metric-container"] label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.65rem !important;
    color: #4a6080 !important;
    letter-spacing: 1px;
    text-transform: uppercase;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
    font-weight: 800 !important;
    color: #00d4ff !important;
  }
  [data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.78rem !important;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: #0c1220;
    border-right: 1px solid #1a2540;
  }
  [data-testid="stSidebar"] .block-container { padding-top: 1rem; }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #00d4ff, #7c3aed) !important;
    color: white !important;
    border: none !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.6rem 2rem !important;
    border-radius: 8px !important;
    width: 100%;
    transition: opacity 0.2s;
    letter-spacing: 0.5px;
  }
  .stButton > button:hover { opacity: 0.88 !important; }

  /* Selectbox & Date */
  .stSelectbox > div > div, .stDateInput > div > div {
    background: #0c1220 !important;
    border-color: #1a2540 !important;
    color: #c8d8f0 !important;
    border-radius: 8px !important;
  }

  /* Headers */
  h1 { font-size: 1.8rem !important; font-weight: 800 !important; color: #c8d8f0 !important; }
  h2 { font-size: 1.1rem !important; font-weight: 700 !important; color: #c8d8f0 !important; border-bottom: 1px solid #1a2540; padding-bottom: 8px; }
  h3 { font-size: 0.95rem !important; font-weight: 700 !important; color: #4a6080 !important; }

  /* Divider */
  hr { border-color: #1a2540 !important; }

  /* Info / success / warning boxes */
  .stAlert { border-radius: 10px !important; font-family: 'Space Mono', monospace !important; font-size: 0.78rem !important; }

  /* Dataframe */
  .stDataFrame { border-radius: 10px; overflow: hidden; }
  [data-testid="stDataFrame"] { border: 1px solid #1a2540; border-radius: 10px; }

  /* Expander */
  .streamlit-expanderHeader {
    background: #0c1220 !important;
    border: 1px solid #1a2540 !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
    color: #4a6080 !important;
  }

  /* Progress bar */
  .stProgress > div > div { background: linear-gradient(90deg, #00d4ff, #7c3aed) !important; }

  /* Badge accent */
  .badge {
    display: inline-block;
    background: rgba(0,212,255,0.1);
    border: 1px solid rgba(0,212,255,0.3);
    color: #00d4ff;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 1px;
    margin-left: 8px;
    vertical-align: middle;
  }
  .model-info-box {
    background: rgba(0,212,255,0.04);
    border: 1px solid rgba(0,212,255,0.12);
    border-radius: 10px;
    padding: 12px 18px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #4a6080;
    line-height: 1.9;
    margin-bottom: 1rem;
  }
  .model-info-box span { color: #00d4ff; }
  .disclaimer {
    background: rgba(255,68,102,0.06);
    border: 1px solid rgba(255,68,102,0.2);
    border-radius: 10px;
    padding: 12px 18px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #ff4466;
    margin-top: 1.5rem;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
EMITEN = {
    "BBCA.JK": "Bank Central Asia",
    "BBRI.JK": "Bank Rakyat Indonesia",
    "TLKM.JK": "Telkom Indonesia",
    "ASII.JK": "Astra International",
    "BMRI.JK": "Bank Mandiri",
    "GOTO.JK": "GoTo Gojek Tokopedia",
    "UNVR.JK": "Unilever Indonesia",
    "ICBP.JK": "Indofood CBP Sukses Makmur",
    "ANTM.JK": "Aneka Tambang",
    "MDKA.JK": "Merdeka Copper Gold",
    "INDF.JK": "Indofood Sukses Makmur",
    "SMGR.JK": "Semen Indonesia",
    "BYAN.JK": "Bayan Resources",
    "ADRO.JK": "Adaro Energy Indonesia",
    "PTBA.JK": "Bukit Asam",
}

fmt_idr = lambda n: f"Rp {n:,.0f}".replace(",", ".")


# ─────────────────────────────────────────────────────────────────────────────
# LSTM helpers
# ─────────────────────────────────────────────────────────────────────────────
def build_model(window: int) -> tf.keras.Model:
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(window, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def make_sequences(data: np.ndarray, window: int):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i, 0])
        y.append(data[i, 0])
    return np.array(X).reshape(-1, window, 1), np.array(y)


@st.cache_data(show_spinner=False)
def fetch_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download & cache data dari Yahoo Finance."""
    end_dt = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=start, end=end_dt, progress=False, auto_adjust=True)
    if df.empty:
        return pd.DataFrame()
    close = df["Close"].dropna().reset_index()
    close.columns = ["Date", "Close"]
    close["Date"] = pd.to_datetime(close["Date"]).dt.date
    return close


def run_prediction(
    ticker: str,
    date_start: str,
    date_end: str,
    forecast_days: int,
    window_size: int,
    epochs: int,
    batch_size: int,
    progress_cb,
    status_cb,
) -> dict:

    # 1. Data
    status_cb("📡 Mengunduh data dari Yahoo Finance…")
    progress_cb(10)
    df = fetch_data(ticker, date_start, date_end)

    if df.empty or len(df) < window_size + 20:
        raise ValueError(
            f"Data tidak cukup ({len(df)} hari). "
            f"Minimal butuh {window_size + 20} hari perdagangan. "
            "Perluas rentang tanggal."
        )

    prices = df["Close"].values.reshape(-1, 1).astype(float)
    dates  = df["Date"].tolist()

    # 2. Normalisasi
    status_cb("🔧 Normalisasi & membuat sequences…")
    progress_cb(25)
    scaler = MinMaxScaler((0, 1))
    scaled = scaler.fit_transform(prices)
    X, y   = make_sequences(scaled, window_size)

    split   = int(len(X) * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # 3. Training
    status_cb(f"🧠 Melatih model LSTM ({epochs} epoch)…")
    progress_cb(35)

    model = build_model(window_size)
    es    = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

    history_cb = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[es],
        verbose=0,
    )
    actual_epochs = len(history_cb.history["loss"])
    progress_cb(75)

    # 4. Prediksi historis
    status_cb("📊 Menghitung prediksi historis…")
    preds_sc = model.predict(X, verbose=0)
    preds    = scaler.inverse_transform(preds_sc).flatten()
    actuals  = prices[window_size:].flatten()
    pred_dates = dates[window_size:]

    # 5. Metrics
    rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
    mape = float(mean_absolute_percentage_error(actuals, preds) * 100)
    ss_r = np.sum((actuals - preds) ** 2)
    ss_t = np.sum((actuals - np.mean(actuals)) ** 2)
    r2   = float(1 - ss_r / ss_t) if ss_t else 0.0
    mae  = float(np.mean(np.abs(actuals - preds)))

    # 6. Forecast
    status_cb(f"🔮 Memproyeksikan {forecast_days} hari ke depan…")
    progress_cb(88)

    last_win = scaled[-window_size:].copy()
    fc_vals  = []
    for _ in range(forecast_days):
        inp = last_win.reshape(1, window_size, 1)
        out = model.predict(inp, verbose=0)[0, 0]
        fc_vals.append(out)
        last_win = np.append(last_win[1:], [[out]], axis=0)

    fc_prices = scaler.inverse_transform(np.array(fc_vals).reshape(-1, 1)).flatten()
    cur = dates[-1]
    fc_dates = []
    while len(fc_dates) < forecast_days:
        cur = cur + timedelta(days=1)
        if cur.weekday() < 5:
            fc_dates.append(cur)

    progress_cb(100)
    status_cb("✅ Selesai!")

    return {
        "pred_dates": pred_dates,
        "actuals":    actuals,
        "preds":      preds,
        "fc_dates":   fc_dates,
        "fc_prices":  fc_prices,
        "metrics":    {"rmse": rmse, "mape": mape, "r2": r2, "mae": mae},
        "model_info": {
            "architecture": "LSTM(64)→Drop(0.2)→LSTM(32)→Drop(0.2)→Dense(16)→Dense(1)",
            "optimizer": "Adam", "loss": "MSE",
            "window_size": window_size,
            "actual_epochs": actual_epochs,
            "total_points": len(prices),
            "train_samples": split,
        },
        "all_dates":  dates,
        "all_prices": prices.flatten(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotly chart
# ─────────────────────────────────────────────────────────────────────────────
def build_chart(result: dict, ticker: str, forecast_days: int) -> go.Figure:
    # Tampilkan 60 data historis terakhir
    n  = min(60, len(result["pred_dates"]))
    pd_ = result["pred_dates"][-n:]
    ac_ = result["actuals"][-n:]
    pr_ = result["preds"][-n:]

    fd_ = result["fc_dates"]
    fp_ = result["fc_prices"]
    last_actual = ac_[-1]

    fig = go.Figure()

    # Aktual
    fig.add_trace(go.Scatter(
        x=pd_, y=ac_,
        name="Aktual", mode="lines",
        line=dict(color="#00d4ff", width=2),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.05)",
    ))

    # Prediksi historis
    fig.add_trace(go.Scatter(
        x=pd_, y=pr_,
        name="Prediksi LSTM", mode="lines",
        line=dict(color="#7c3aed", width=1.5, dash="dot"),
    ))

    # Forecast
    fc_x = [pd_[-1]] + list(fd_)
    fc_y = [last_actual] + list(fp_)
    fig.add_trace(go.Scatter(
        x=fc_x, y=fc_y,
        name=f"Forecast +{forecast_days} Hari", mode="lines+markers",
        line=dict(color="#00ff88", width=2),
        marker=dict(color="#00ff88", size=6),
        fill="tozeroy", fillcolor="rgba(0,255,136,0.04)",
    ))

    # Garis pemisah historis–forecast
    fig.add_vline(
        x=str(pd_[-1]), line_dash="dash",
        line_color="rgba(255,255,255,0.15)", line_width=1,
    )
    fig.add_annotation(
        x=str(pd_[-1]), y=max(ac_),
        text="← Historis | Forecast →",
        showarrow=False,
        font=dict(color="#4a6080", size=10, family="Space Mono"),
        xshift=0, yshift=12,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#060a10",
        plot_bgcolor="#0c1220",
        font=dict(family="Space Mono", color="#c8d8f0", size=11),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10),
        ),
        xaxis=dict(
            gridcolor="#1a2540", showgrid=True,
            tickfont=dict(size=10),
        ),
        yaxis=dict(
            gridcolor="#1a2540", showgrid=True,
            tickprefix="Rp ", tickformat=",.0f",
            tickfont=dict(size=10),
        ),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0c1220", bordercolor="#1a2540", font=dict(family="Space Mono", size=11)),
        margin=dict(l=10, r=10, t=40, b=10),
        height=420,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Loss chart
# ─────────────────────────────────────────────────────────────────────────────
def build_loss_chart(train_loss, val_loss) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=train_loss, name="Train Loss", line=dict(color="#00d4ff", width=2)))
    fig.add_trace(go.Scatter(y=val_loss,   name="Val Loss",   line=dict(color="#7c3aed", width=2)))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#060a10", plot_bgcolor="#0c1220",
        font=dict(family="Space Mono", color="#c8d8f0", size=10),
        xaxis=dict(gridcolor="#1a2540", title="Epoch"),
        yaxis=dict(gridcolor="#1a2540", title="Loss (MSE)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10),
        height=240,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 IHSG LSTM Predictor")
    st.markdown('<span class="badge">LSTM MODEL</span>', unsafe_allow_html=True)
    st.markdown("---")

    ticker_options = {f"{k} — {v}": k for k, v in EMITEN.items()}
    ticker_label   = st.selectbox("🏢 Kode Emiten", list(ticker_options.keys()))
    ticker         = ticker_options[ticker_label]

    st.markdown("#### 📅 Rentang Tanggal")
    col_s, col_e = st.columns(2)
    with col_s:
        date_start = st.date_input("Mulai", value=date(2022, 1, 1), label_visibility="collapsed")
    with col_e:
        date_end   = st.date_input("Akhir", value=date.today(),     label_visibility="collapsed")

    st.caption("Mulai &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Akhir")

    st.markdown("---")
    with st.expander("⚙️ Parameter LSTM"):
        forecast_days = st.slider("Forecast Days",  1,  30, 7)
        window_size   = st.slider("Window Size",   10,  60, 30)
        epochs        = st.slider("Max Epochs",    10, 200, 50)
        batch_size    = st.select_slider("Batch Size", [8, 16, 32, 64], value=16)

    st.markdown("---")
    run_btn = st.button("⚡  Proses Prediksi")

    st.markdown("""
    <div style='font-family:Space Mono,monospace;font-size:0.65rem;color:#2a4060;margin-top:2rem;line-height:1.8'>
    Data: Yahoo Finance<br>
    Model: TensorFlow/Keras<br>
    Viz: Plotly
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"## 📊 Prediksi Harga Saham &nbsp;<span class='badge'>IHSG · Yahoo Finance</span>", unsafe_allow_html=True)
st.markdown(f"**{EMITEN.get(ticker, ticker)}** `({ticker})`")
st.markdown("---")

if not run_btn:
    st.info("👈 Pilih emiten dan rentang tanggal di sidebar, lalu klik **⚡ Proses Prediksi**.")
    st.markdown("""
    **Cara kerja pipeline:**
    1. 📡 Download data historis dari **Yahoo Finance**
    2. 🔧 Normalisasi harga dengan **MinMaxScaler**
    3. 🧠 Latih model **LSTM 2-layer** dengan EarlyStopping
    4. 📊 Prediksi harga historis vs aktual
    5. 🔮 Proyeksi harga **N hari ke depan**
    """)

else:
    # Validasi
    if date_start >= date_end:
        st.error("❌ Tanggal mulai harus lebih awal dari tanggal akhir.")
        st.stop()
    if (date_end - date_start).days < 90:
        st.error("❌ Rentang tanggal minimal 90 hari untuk hasil LSTM yang baik.")
        st.stop()

    # Run
    status_text = st.empty()
    prog_bar    = st.progress(0)

    try:
        result = run_prediction(
            ticker=ticker,
            date_start=str(date_start),
            date_end=str(date_end),
            forecast_days=forecast_days,
            window_size=window_size,
            epochs=epochs,
            batch_size=batch_size,
            progress_cb=lambda v: prog_bar.progress(v),
            status_cb=lambda s: status_text.markdown(f"**{s}**"),
        )
    except ValueError as e:
        prog_bar.empty(); status_text.empty()
        st.error(f"❌ {e}")
        st.stop()
    except Exception as e:
        prog_bar.empty(); status_text.empty()
        st.error(f"❌ Error tidak terduga: {e}")
        st.stop()

    prog_bar.empty()
    status_text.empty()

    # ── Metrics ───────────────────────────────────────────────────────────────
    m   = result["metrics"]
    mi  = result["model_info"]
    ac  = result["actuals"]
    pr  = result["preds"]
    fp  = result["fc_prices"]

    last_actual   = float(ac[-1])
    last_forecast = float(fp[-1])
    change_pct    = (last_forecast - last_actual) / last_actual * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Harga Terakhir",   fmt_idr(last_actual),   f"{str(result['pred_dates'][-1])}")
    c2.metric("Prediksi Akhir",   fmt_idr(last_forecast), f"{change_pct:+.2f}%")
    c3.metric("RMSE",             f"{m['rmse']:,.2f}")
    c4.metric("MAPE",             f"{m['mape']:.2f}%")
    c5.metric("R² Score",         f"{m['r2']:.4f}")

    st.markdown("---")

    # ── Model info ────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="model-info-box">
      <span>ARSITEKTUR :</span> {mi['architecture']}<br>
      <span>OPTIMIZER  :</span> {mi['optimizer']} &nbsp;|&nbsp;
      <span>LOSS       :</span> {mi['loss']} &nbsp;|&nbsp;
      <span>WINDOW     :</span> {mi['window_size']} hari &nbsp;|&nbsp;
      <span>EPOCH      :</span> {mi['actual_epochs']} (actual) &nbsp;|&nbsp;
      <span>DATA       :</span> {mi['total_points']} titik &nbsp;|&nbsp;
      <span>TRAIN      :</span> {mi['train_samples']} sampel
    </div>
    """, unsafe_allow_html=True)

    # ── Chart ─────────────────────────────────────────────────────────────────
    st.markdown("### 📈 Grafik Harga Historis & Prediksi")
    fig = build_chart(result, ticker, forecast_days)
    st.plotly_chart(fig, use_container_width=True)

    # ── Tabs: Tabel + Loss chart ──────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📋 Tabel Data", "📉 Training Loss", "🔮 Detail Forecast"])

    with tab1:
        n = min(60, len(result["pred_dates"]))
        rows = []
        for i in range(len(result["pred_dates"]) - n, len(result["pred_dates"])):
            d_   = result["pred_dates"][i]
            act_ = float(result["actuals"][i])
            prd_ = float(result["preds"][i])
            diff = act_ - prd_
            rows.append({
                "Tanggal":          str(d_),
                "Aktual (IDR)":     f"{act_:,.0f}",
                "Prediksi (IDR)":   f"{prd_:,.0f}",
                "Selisih":          f"{diff:+,.0f}",
                "Error %":          f"{abs(diff/act_*100):.2f}%",
                "Tipe":             "AKTUAL",
            })
        for i in range(len(result["fc_dates"])):
            rows.append({
                "Tanggal":          str(result["fc_dates"][i]),
                "Aktual (IDR)":     "—",
                "Prediksi (IDR)":   f"{float(result['fc_prices'][i]):,.0f}",
                "Selisih":          "—",
                "Error %":          "—",
                "Tipe":             "FORECAST",
            })

        df_display = pd.DataFrame(rows)
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        # Download CSV
        csv = df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV",
            data=csv,
            file_name=f"{ticker}_lstm_prediction.csv",
            mime="text/csv",
        )

    with tab2:
        st.markdown("**Loss per epoch selama training (train vs validation)**")
        # Simpan loss di session_state karena model sudah selesai training
        if "train_loss" in st.session_state and "val_loss" in st.session_state:
            fig_loss = build_loss_chart(st.session_state["train_loss"], st.session_state["val_loss"])
            st.plotly_chart(fig_loss, use_container_width=True)
        else:
            st.info("Loss chart tersedia setelah training. Jalankan ulang untuk melihat kurva loss.")

    with tab3:
        st.markdown(f"**Proyeksi harga {forecast_days} hari ke depan**")
        fc_df = pd.DataFrame({
            "Tanggal":  [str(d) for d in result["fc_dates"]],
            "Forecast (IDR)": [f"{v:,.0f}" for v in result["fc_prices"]],
            "Perubahan vs Terakhir": [f"{(v-last_actual)/last_actual*100:+.2f}%" for v in result["fc_prices"]],
        })
        st.dataframe(fc_df, use_container_width=True, hide_index=True)

        # Mini line chart forecast
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=[str(d) for d in result["fc_dates"]], y=result["fc_prices"],
            mode="lines+markers",
            line=dict(color="#00ff88", width=2),
            marker=dict(size=8, color="#00ff88"),
            fill="tozeroy", fillcolor="rgba(0,255,136,0.06)",
        ))
        fig_fc.update_layout(
            template="plotly_dark",
            paper_bgcolor="#060a10", plot_bgcolor="#0c1220",
            font=dict(family="Space Mono", color="#c8d8f0", size=10),
            xaxis=dict(gridcolor="#1a2540"),
            yaxis=dict(gridcolor="#1a2540", tickprefix="Rp ", tickformat=",.0f"),
            margin=dict(l=10, r=10, t=20, b=10),
            height=220, showlegend=False,
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    # ── Disclaimer ────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="disclaimer">
      ⚠️ <strong>Disclaimer:</strong> Prediksi ini hanya untuk tujuan edukasi dan riset.
      Hasil model LSTM <strong>bukan merupakan saran investasi</strong>.
      Harga saham dipengaruhi banyak faktor yang tidak dapat sepenuhnya diprediksi oleh model matematis.
    </div>
    """, unsafe_allow_html=True)
