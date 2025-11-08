# dashboard.py  — Advanced Smart Cardiology Dashboard (single file)
# Features:
#  - realistic ECG generator (P-QRS-T)
#  - synthetic dataset generator (100 csv patients)
#  - sqlite event logging
#  - realistic 2D Lottie human heart animation synced to BPM
#  - imaging/EHR upload, Data Explorer, Event history, simple AI/chatbox mock
#  - single-file, ready to run with streamlit

import os
import time
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import streamlit as st
import streamlit.components.v1 as components

# Optional: heartpy for robust BPM detection (not required)
try:
    import heartpy as hp
    HEARTPY_AVAILABLE = True
except Exception:
    HEARTPY_AVAILABLE = False

# ---------------- Configuration ----------------
DATA_DIR = "datasets"
IMAGING_DIR = "imaging"
DATA_CSV_SAMPLE = os.path.join("data", "sample_ehr.csv")
EVENT_DB = "events.db"

NUM_DATASETS = 100
ROWS_PER_DATASET = 1200
FS_ECG = 250
ECG_VIEW_S = 6

DEFAULT_SPEED = 0.06

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGING_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# ---------------- SQLite event logging ----------------
def init_event_db():
    con = sqlite3.connect(EVENT_DB)
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset TEXT,
            patient_id TEXT,
            timestamp TEXT,
            bpm INTEGER,
            event TEXT
        )
    """)
    con.commit()
    con.close()

def log_event_sql(dataset, patient_id, bpm, event_text):
    try:
        con = sqlite3.connect(EVENT_DB)
        cur = con.cursor()
        cur.execute("""INSERT INTO events (dataset, patient_id, timestamp, bpm, event)
                       VALUES (?, ?, ?, ?, ?)""",
                    (dataset, patient_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                     None if bpm is None else int(bpm), event_text))
        con.commit()
        con.close()
    except Exception as e:
        print("Event log failed:", e)

def read_events_sql(limit=500):
    try:
        con = sqlite3.connect(EVENT_DB)
        cur = con.cursor()
        cur.execute("SELECT dataset,patient_id,timestamp,bpm,event FROM events ORDER BY id DESC LIMIT ?", (limit,))
        rows = cur.fetchall()
        con.close()
        cols = ["dataset","patient_id","timestamp","bpm","event"]
        return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    except Exception as e:
        print("Read events failed:", e)
        return pd.DataFrame(columns=["dataset","patient_id","timestamp","bpm","event"])

init_event_db()

# ---------------- Utility ----------------
def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Failed to read {path}: {e}")
        return None

# ---------------- Realistic ECG generator ----------------
def generate_realistic_ecg_segment(duration_sec=8.0, fs=FS_ECG, hr=75, noise_level=0.02, drift_amp=0.02):
    n = int(np.round(duration_sec * fs))
    t = np.linspace(0, duration_sec, n, endpoint=False)
    period = 60.0 / max(25, hr)
    ecg = np.zeros_like(t)
    beat_times = np.arange(0, duration_sec + 0.1, period)
    for bt in beat_times:
        p_pos = bt + 0.12 * period
        q_pos = bt + 0.22 * period
        r_pos = bt + 0.25 * period
        s_pos = bt + 0.29 * period
        t_pos = bt + 0.45 * period

        p_w = 0.025 + 0.005 * np.random.rand()
        q_w = 0.012
        r_w = 0.008
        s_w = 0.012
        t_w = 0.04 + 0.01 * np.random.rand()

        p_a = 0.12 * (0.8 + 0.4 * np.random.rand())
        q_a = -0.18 * (0.8 + 0.3 * np.random.rand())
        r_a = 1.0 * (1.0 + 0.1 * (np.random.rand()-0.5))
        s_a = -0.25 * (0.8 + 0.3 * np.random.rand())
        t_a = 0.35 * (0.8 + 0.4 * np.random.rand())

        ecg += p_a * np.exp(-((t - p_pos) ** 2) / (2 * p_w ** 2))
        ecg += q_a * np.exp(-((t - q_pos) ** 2) / (2 * q_w ** 2))
        ecg += r_a * np.exp(-((t - r_pos) ** 2) / (2 * r_w ** 2))
        ecg += s_a * np.exp(-((t - s_pos) ** 2) / (2 * s_w ** 2))
        ecg += t_a * np.exp(-((t - t_pos) ** 2) / (2 * t_w ** 2))

    drift = drift_amp * np.sin(2 * np.pi * 0.05 * t) + 0.01 * np.sin(2 * np.pi * 0.15 * t)
    noise = noise_level * np.random.randn(n)
    ecg = ecg + drift + noise
    return t, ecg

# ---------------- BPM estimation ----------------
def estimate_bpm_from_segment(segment, fs=FS_ECG):
    if len(segment) < int(0.5 * fs):
        return None
    if HEARTPY_AVAILABLE:
        try:
            wd, m = hp.process(np.array(segment), sample_rate=fs, report_time=False)
            bpm = int(round(m.get('bpm', 0)))
            return bpm
        except Exception:
            pass
    arr = np.array(segment)
    thr = np.mean(arr) + 0.5 * np.std(arr)
    peaks = np.where(arr > thr)[0]
    if len(peaks) < 2:
        return None
    min_dist = int(0.25 * fs)
    filtered = []
    last = -999
    for p in peaks:
        if p - last > min_dist:
            filtered.append(p)
            last = p
    if len(filtered) < 2:
        return None
    duration_sec = len(arr) / fs
    rate = (len(filtered) / duration_sec) * 60.0
    return int(round(rate))

# ---------------- Synthetic dataset generator ----------------
def generate_synthetic_datasets(n=NUM_DATASETS, rows=ROWS_PER_DATASET, force=False):
    existing = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".csv")])
    if existing and not force:
        return len(existing)
    os.makedirs(DATA_DIR, exist_ok=True)
    for i in range(1, n + 1):
        t_index = pd.date_range("2025-11-06 00:00:00", periods=rows, freq="S")
        base_hr = np.random.randint(60, 85)
        drift = (np.sin(np.linspace(0, 6*np.pi, rows)) * np.random.uniform(0,4))
        hr = np.clip((base_hr + drift + np.random.randint(-3,4,size=rows)).astype(int), 30, 190)
        ecg_coarse = 0.15 * np.sin(2*np.pi*1.2*np.linspace(0, rows/FS_ECG, rows)) + 0.03 * np.random.randn(rows)
        spo2 = np.clip(98 + np.random.randn(rows) * 0.6, 85, 100).round(1)
        temp = (36.3 + np.random.randn(rows) * 0.18).round(1)
        bp_sys = np.random.randint(105, 145, rows)
        bp_dia = np.random.randint(65, 95, rows)
        resp = np.random.randint(12, 20, rows)
        stress = np.clip(np.random.normal(35, 15, rows), 1, 99).round(1)

        df = pd.DataFrame({
            "timestamp": t_index.strftime("%Y-%m-%d %H:%M:%S"),
            "ecg": ecg_coarse,
            "hr": hr,
            "spo2": spo2,
            "bp_sys": bp_sys,
            "bp_dia": bp_dia,
            "temp": temp,
            "resp": resp,
            "stress": stress
        })
        fname = os.path.join(DATA_DIR, f"patient_{i:03}.csv")
        df.to_csv(fname, index=False)
    return n

if not any(f.endswith(".csv") for f in os.listdir(DATA_DIR)):
    # show user in browser that generation may happen (only first run)
    st.info(f"Generating {NUM_DATASETS} synthetic datasets. This may take a moment (runs once).")
    generate_synthetic_datasets()

# ---------------- Helpers ----------------
def list_datasets():
    return sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".csv")])

def load_dataset(name):
    path = os.path.join(DATA_DIR, name)
    return safe_read_csv(path)

def save_uploaded_image(uploaded_file):
    fname = os.path.join(IMAGING_DIR, uploaded_file.name)
    with open(fname, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return fname

def compute_ema(old, new, alpha):
    if old is None:
        return new
    return (1 - alpha) * old + alpha * new

# ---------------- Lottie helper ----------------
def lottie_player_html(lottie_url, speed=1.0, loop=True, autoplay=True, height=320):
    # Uses lottie-player webcomponent from unpkg CDN
    loop_js = "true" if loop else "false"
    autoplay_js = "true" if autoplay else "false"
    html = f"""
    <script src="https://unpkg.com/@lottiefiles/lottie-player@latest/dist/lottie-player.js"></script>
    <div style="display:flex; justify-content:center; align-items:center;">
      <lottie-player
         src="{lottie_url}"
         background="transparent"
         speed="{speed}"
         loop="{loop_js}"
         autoplay="{autoplay_js}"
         style="width:100%; max-width:520px; height:{height}px;">
      </lottie-player>
    </div>
    """
    return html

# ---------------- START UI ----------------
st.set_page_config(page_title="Smart Cardiology — Hospital Style", layout="wide")
st.title("💓 Smart Cardiology — Hospital-Style Realistic Monitor")
st.caption("Real ECG (P-QRS-T) + adaptive baseline + synthetic datasets + event logging + 2D human heart animation")

# Sidebar
st.sidebar.header("Controls")
dataset_files = list_datasets()
selected_dataset = st.sidebar.selectbox("Select dataset (patient)", dataset_files, index=0 if dataset_files else None)
speed = st.sidebar.slider("Update speed (s frame)", 0.02, 0.5, DEFAULT_SPEED, 0.01)
ecg_fs = st.sidebar.slider("ECG generator FS (Hz)", 200, 500, FS_ECG, 50)
ecg_window_sec = st.sidebar.slider("ECG window (s)", 3, 12, ECG_VIEW_S)
display_window_samples = int(ecg_window_sec * ecg_fs)
start_btn = st.sidebar.button("▶️ Start Monitor")
stop_btn = st.sidebar.button("⏸ Stop Monitor")
auto_loop = st.sidebar.checkbox("Auto-loop dataset at EOF", value=True)
generate_more = st.sidebar.number_input("Generate additional datasets", min_value=0, max_value=500, value=0, step=10)
if generate_more and st.sidebar.button("Generate now"):
    generate_synthetic_datasets(n=generate_more, rows=ROWS_PER_DATASET, force=False)
    st.experimental_rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Adaptive")
ema_alpha = st.sidebar.slider("Baseline EMA alpha", 0.01, 0.3, 0.06, 0.01)
th_high = st.sidebar.number_input("Tachy threshold (BPM)", min_value=90, max_value=220, value=140)
th_low = st.sidebar.number_input("Brady threshold (BPM)", min_value=20, max_value=80, value=45)
th_dev = st.sidebar.number_input("Deviation from baseline (BPM) to alert", min_value=5, max_value=60, value=18)

st.sidebar.markdown("---")
st.sidebar.subheader("Imaging / EHR")
uploaded_img = st.sidebar.file_uploader("Upload image (png/jpg)", type=["png","jpg","jpeg"])
uploaded_ehr = st.sidebar.file_uploader("Upload EHR CSV", type=["csv"])
if uploaded_img is not None:
    saved = save_uploaded_image(uploaded_img)
    st.sidebar.success(f"Saved image to {saved}")
if uploaded_ehr is not None:
    try:
        df_ehr = pd.read_csv(uploaded_ehr)
        df_ehr.to_csv(DATA_CSV_SAMPLE, index=False)
        st.sidebar.success("EHR saved to data/sample_ehr.csv")
    except Exception as e:
        st.sidebar.error("Failed to save EHR CSV: " + str(e))

# Top KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Dataset", selected_dataset or "None")
k2.metric("ECG FS", f"{ecg_fs} Hz")
k3.metric("Window (s)", ecg_window_sec)
k4.metric("Events logged", len(read_events_sql(500)))

# Session state
if "running" not in st.session_state:
    st.session_state.running = False
if start_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False

if "positions" not in st.session_state:
    st.session_state.positions = {f:0 for f in dataset_files}
if "ecg_buffer" not in st.session_state:
    st.session_state.ecg_buffer = []
if "hr_buffer" not in st.session_state:
    st.session_state.hr_buffer = []
if "baseline_map" not in st.session_state:
    st.session_state.baseline_map = {}
if "events_memory" not in st.session_state:
    st.session_state.events_memory = []
if "injections" not in st.session_state:
    st.session_state.injections = {}

# Tabs
tab_monitor, tab_data, tab_imaging, tab_history, tab_ai = st.tabs(
    ["Monitor", "Data Explorer", "Imaging/EHR", "Event History", "AI / Models"]
)

# ---------------- Monitor ----------------
with tab_monitor:
    st.subheader("🩺 Real-Time Hospital-Style ECG Monitor")

    left, mid, right = st.columns([1.2, 2.8, 1.0])

    with left:
        st.markdown("### Patient Info / Controls")
        pid = selected_dataset.replace(".csv", "") if selected_dataset else "unknown"
        st.write(f"*Patient ID:* {pid}")
        inject_tachy = st.button("🚨 Inject Tachy (10 s)")
        inject_brady = st.button("⚠ Inject Brady (10 s)")
        inject_noise = st.button("💥 Inject Noise (6 s)")
        now = time.time()
        if inject_tachy:
            st.session_state.injections["tachy_until"] = now + 10
        if inject_brady:
            st.session_state.injections["brady_until"] = now + 10
        if inject_noise:
            st.session_state.injections["noise_until"] = now + 6
        st.markdown("---")
        st.info("Use side-bar sliders to tune speed, thresholds, etc.")

    with mid:
        st.markdown("### ECG Waveform (realistic)")
        ecg_plot_area = st.empty()
        st.markdown("### Heart-Rate Trend")
        hr_chart = st.empty()
        st.markdown("### Animated 2D Beating Human Heart")
        heart_area = st.empty()
        st.markdown("### Current Vitals")
        vitals_box = st.empty()

    with right:
        st.markdown("### Alerts")
        alert_box = st.empty()
        st.markdown("### Event Log")
        log_box = st.empty()

    # streaming logic
    if selected_dataset:
        df = load_dataset(selected_dataset)
        if df is None:
            st.error("Failed to load dataset.")
        else:
            total_rows = len(df)
            pos = st.session_state.positions.get(selected_dataset, 0)

            if "ecg_sig" not in st.session_state:
                _, sig = generate_realistic_ecg_segment(duration_sec=8, fs=ecg_fs, hr=75)
                st.session_state.ecg_sig = sig
                st.session_state.ecg_idx = 0

            # run a small number of inner steps to make it responsive
            for _ in range(max(1, int(1 / max(speed, 0.02)))):
                if not st.session_state.running:
                    break

                if pos >= total_rows:
                    if auto_loop:
                        pos = 0
                    else:
                        st.session_state.running = False
                        break

                row = df.iloc[pos]
                hr_now = int(row.get("hr", 75))
                curr_time = time.time()
                if st.session_state.injections.get("tachy_until", 0) > curr_time:
                    hr_now = max(hr_now, 150)
                if st.session_state.injections.get("brady_until", 0) > curr_time:
                    hr_now = min(hr_now, 40)
                noise_factor = 0.0
                if st.session_state.injections.get("noise_until", 0) > curr_time:
                    noise_factor = 0.6

                ecg_point = float(st.session_state.ecg_sig[st.session_state.ecg_idx])
                if noise_factor:
                    ecg_point += np.random.randn() * noise_factor * 0.05

                st.session_state.ecg_buffer.append(ecg_point)
                if len(st.session_state.ecg_buffer) > display_window_samples:
                    st.session_state.ecg_buffer = st.session_state.ecg_buffer[-display_window_samples:]

                st.session_state.ecg_idx += 1
                if st.session_state.ecg_idx >= len(st.session_state.ecg_sig):
                    new_hr = int(hr_now + np.random.randint(-6, 6))
                    _, st.session_state.ecg_sig = generate_realistic_ecg_segment(duration_sec=8, fs=ecg_fs, hr=new_hr)
                    st.session_state.ecg_idx = 0

                if "hr_smooth" not in st.session_state:
                    st.session_state.hr_smooth = hr_now
                st.session_state.hr_smooth = 0.9 * st.session_state.hr_smooth + 0.1 * hr_now
                st.session_state.hr_buffer.append(st.session_state.hr_smooth)
                if len(st.session_state.hr_buffer) > 200:
                    st.session_state.hr_buffer = st.session_state.hr_buffer[-200:]

                # Plot ECG (matplotlib) with hospital-style green on black
                fig, ax = plt.subplots(figsize=(8,2.2))
                ax.plot(st.session_state.ecg_buffer, color="lime", linewidth=1.4)
                ax.set_ylim(-1.5, 2.2)
                ax.axis("off")
                fig.patch.set_facecolor("black")
                ax.set_facecolor("black")
                ecg_plot_area.pyplot(fig, clear_figure=True)

                # HR trend
                hr_chart.line_chart(st.session_state.hr_buffer[-200:])

                # Vitals table
                latest = {
                    "Heart Rate (BPM)": round(st.session_state.hr_smooth, 1),
                    "SpO₂ (%)": row.get("spo2", np.nan),
                    "BP (mmHg)": f"{int(row.get('bp_sys',0))}/{int(row.get('bp_dia',0))}",
                    "Temp (°C)": row.get("temp", np.nan),
                    "Resp Rate": row.get("resp", np.nan),
                    "Stress (%)": row.get("stress", np.nan)
                }
                vitals_box.table(pd.DataFrame(latest.items(), columns=["Metric", "Value"]))

                # Adaptive baseline and alerts
                bpm_calc = estimate_bpm_from_segment(st.session_state.ecg_buffer[-min(len(st.session_state.ecg_buffer), int(ecg_fs*3)):], fs=ecg_fs)
                base = st.session_state.baseline_map.get(selected_dataset, None)
                if bpm_calc is not None:
                    base = compute_ema(base, bpm_calc, ema_alpha)
                    st.session_state.baseline_map[selected_dataset] = base

                alerted = False
                if bpm_calc:
                    if bpm_calc >= th_high:
                        msg = f"{datetime.now().strftime('%H:%M:%S')} — 🚨 Tachycardia {bpm_calc} BPM"
                        alert_box.error(msg)
                        log_event_sql(selected_dataset, pid, bpm_calc, "Tachycardia")
                        st.session_state.events_memory.append(msg)
                        alerted = True
                    elif bpm_calc <= th_low:
                        msg = f"{datetime.now().strftime('%H:%M:%S')} — ⚠ Bradycardia {bpm_calc} BPM"
                        alert_box.warning(msg)
                        log_event_sql(selected_dataset, pid, bpm_calc, "Bradycardia")
                        st.session_state.events_memory.append(msg)
                        alerted = True
                    elif base and abs(bpm_calc - base) >= th_dev:
                        msg = f"{datetime.now().strftime('%H:%M:%S')} — ⚠ Deviation ({bpm_calc} vs {int(base)})"
                        alert_box.warning(msg)
                        log_event_sql(selected_dataset, pid, bpm_calc, "BaselineDeviation")
                        st.session_state.events_memory.append(msg)
                        alerted = True
                if not alerted:
                    alert_box.success("✅ Vitals Stable")

                if st.session_state.events_memory:
                    log_box.write("\n".join(st.session_state.events_memory[-5:][::-1]))

                # --- Heart animation (Lottie) synced to HR ---
                bpm_for_speed = np.clip(int(round(st.session_state.hr_smooth if "hr_smooth" in st.session_state else hr_now)), 30, 180)
                # Map BPM to speed multiplier (slower Lottie speed for lower HR)
                speed_factor = float(np.interp(bpm_for_speed, [30, 180], [0.6, 2.0]))

                # Lottie animation URL — realistic stylized heart (hosted JSON)
                # NOTE: If this URL becomes unavailable, replace with another Lottie JSON URL
                lottie_url = "https://assets2.lottiefiles.com/packages/lf20_0yfsb3a1.json"

                try:
                    html = lottie_player_html(lottie_url, speed=speed_factor, height=340)
                    heart_area.components.html(html, height=360)
                except Exception as e:
                    heart_area.write("⚠️ Heart animation failed to load.")
                    print("Lottie embed error:", e)

                pos += 1
                st.session_state.positions[selected_dataset] = pos
                time.sleep(speed)

    else:
        st.info("No dataset selected. Upload or generate datasets from the sidebar.")

# ---------------- Data Explorer ----------------
with tab_data:
    st.subheader("📂 Dataset Explorer")
    if dataset_files:
        chosen = st.selectbox("Select dataset", dataset_files, key="data_explorer_select")
        df_preview = load_dataset(chosen)
        if df_preview is not None:
            st.dataframe(df_preview.head(12))
            st.write(f"Rows : {len(df_preview)}")
            if st.button("Download sample CSV"):
                st.download_button("Download", df_preview.to_csv(index=False), file_name=chosen, mime="text/csv")
        else:
            st.error("Failed to read dataset.")
    else:
        st.info("No datasets found. Generate them from the sidebar.")

# ---------------- Imaging / EHR ----------------
with tab_imaging:
    st.subheader("🧬 Imaging / EHR")
    imgs = [f for f in os.listdir(IMAGING_DIR) if f.lower().endswith((".png",".jpg",".jpeg"))]
    if imgs:
        for im in imgs[-6:][::-1]:
            st.image(os.path.join(IMAGING_DIR, im), caption=im, width=220)
    else:
        st.info("Upload images (x-ray, MRI) from sidebar to view them here.")
    if os.path.exists(DATA_CSV_SAMPLE):
        st.markdown("### Sample EHR Table")
        ehr = pd.read_csv(DATA_CSV_SAMPLE)
        st.dataframe(ehr.head(10))
    else:
        st.info("Upload EHR CSV in sidebar to preview records.")

# ---------------- Event History ----------------
with tab_history:
    st.subheader("🧾 Event History (Log from SQLite)")
    events_df = read_events_sql(500)
    if not events_df.empty:
        st.dataframe(events_df)
        if st.button("🗑 Clear Events Database"):
            try:
                os.remove(EVENT_DB)
            except Exception:
                pass
            init_event_db()
            st.success("Cleared event database.")
    else:
        st.info("No events logged yet.")

# ---------------- AI / Models (mock chatbox) ----------------
with tab_ai:
    st.subheader("🧠 AI / Models (Demo Chat + Feature Export)")
    st.write("This pane demonstrates integration points for future ML models (arrhythmia detection, risk stratification).")

    colA, colB = st.columns([2,1])
    with colA:
        user_q = st.text_input("Ask the AI about the current patient (example: 'Is this tachycardia?')", "")
        if st.button("Ask AI"):
            # Mock AI answer logic (simple rule-based demo)
            last_hr = None
            if "hr_smooth" in st.session_state:
                last_hr = int(round(st.session_state.hr_smooth))
            if not last_hr:
                st.info("No live HR available — start the monitor.")
            else:
                if last_hr >= th_high:
                    st.markdown(f"**AI (mock):** 🚨 The current heart-rate {last_hr} BPM meets tachycardia threshold. Recommend urgent review.")
                elif last_hr <= th_low:
                    st.markdown(f"**AI (mock):** ⚠ The current heart-rate {last_hr} BPM meets bradycardia threshold. Check for symptoms & telemetry.")
                else:
                    st.markdown(f"**AI (mock):** ✅ HR {last_hr} BPM within expected range. No immediate action required.")
    with colB:
        if st.button("Generate feature summary for training"):
            rows = []
            for f in dataset_files[:100]:
                d = load_dataset(f)
                if d is None:
                    continue
                rows.append({
                    "dataset": f,
                    "hr_mean": d["hr"].mean(),
                    "hr_std": d["hr"].std(),
                    "spo2_mean": d["spo2"].mean(),
                    "stress_mean": d["stress"].mean()
                })
            feat = pd.DataFrame(rows)
            feat.to_csv("combined_features.csv", index=False)
            st.success("Saved combined_features.csv for AI training.")

st.markdown("---")
st.caption("Smart Cardiology © 2025 — Realistic ECG Monitor with adaptive baseline, synthetic datasets, and human-heart animation")
