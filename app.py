"""
Dashboard Streamlit — Ekstraksi PDR (Photoplethysmography-Derived Respiration)
dari Sinyal rPPG menggunakan DWT Manual (Algoritma Mallat / à trous).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dsp_utils import (
    HR_BAND,
    N_IDX,
    RESP_BAND,
    analyze_roi,
    compute_fft_spectrum,
    compute_filter_bank,
    dataframe_to_csv_bytes,
    generate_demo_rppg_dataframe,
    init_mallat_filters,
    preprocess_dataframe,
    summarize_all_dwt_levels,
)

APP_DIR = Path(__file__).resolve().parent
MAX_LEVEL = 6

st.set_page_config(
    page_title="PDR Analyzer — DWT Mallat Manual",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_preprocess(df: pd.DataFrame) -> Dict[str, object]:
    return preprocess_dataframe(df)


@st.cache_data(show_spinner=False)
def cached_filter_bank(fs: float, max_level: int = MAX_LEVEL):
    h, g = init_mallat_filters()
    freqs_resp, hw, gw, q_resp = compute_filter_bank(fs, h, g, max_level=max_level)
    return h, g, freqs_resp, hw, gw, q_resp


@st.cache_data(show_spinner=False)
def cached_analyze_all_rois(
    roi_signals: Dict[str, np.ndarray],
    t_uniform: np.ndarray,
    t_start: float,
    t_end: float,
    fs: float,
    target_lvl: int,
):
    h, g = init_mallat_filters()
    mask = (t_uniform >= t_start) & (t_uniform <= t_end)
    t_seg = t_uniform[mask]
    results = {
        name: analyze_roi(sig[mask], fs, target_lvl, h, g, max_level=MAX_LEVEL)
        for name, sig in roi_signals.items()
    }
    return t_seg, mask, results


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def list_local_csv_files() -> list[Path]:
    return sorted(APP_DIR.glob("*.csv"))


# ==================== SIDEBAR: DATA & KONTROL ====================
st.sidebar.title("🫁 PDR Analyzer")
st.sidebar.caption("rPPG → Respiratory Rate (DWT Mallat Manual)")

local_csvs = list_local_csv_files()
source_options = ["Upload CSV"]
if local_csvs:
    source_options.append("File CSV di Folder Project")
source_options.append("Data Demo (Sintetis)")

default_src_idx = 1 if local_csvs else 0
data_source = st.sidebar.radio("Sumber Data", source_options, index=default_src_idx)

df_raw: pd.DataFrame | None = None
dataset_label = ""

if data_source == "Upload CSV":
    uploaded = st.sidebar.file_uploader(
        "Unggah file CSV rPPG",
        type=["csv"],
        help="File CSV harus memiliki kolom 'timestamp' dan minimal satu kolom sinyal '*_G_raw' (atau numerik).",
    )
    if uploaded is not None:
        df_raw = pd.read_csv(uploaded)
        dataset_label = uploaded.name
    else:
        st.sidebar.info(
            "Belum ada file diunggah. Kamu bisa unggah CSV di atas atau pilih **Data Demo (Sintetis)** untuk mencoba."
        )
elif data_source == "File CSV di Folder Project":
    selected_file = st.sidebar.selectbox(
        "Pilih CSV Lokal",
        local_csvs,
        format_func=lambda p: p.name,
    )
    if selected_file is not None:
        df_raw = pd.read_csv(selected_file)
        dataset_label = selected_file.name
else:
    with st.sidebar.expander("Pengaturan Data Demo", expanded=False):
        demo_dur = st.slider("Durasi (detik)", 20.0, 90.0, 45.0, 5.0)
        demo_fs = st.slider("Fs Kamera (Hz)", 15.0, 35.0, 30.0, 1.0)
        demo_resp = st.slider("True Resp Rate (BPM)", 8.0, 22.0, 15.0, 0.5)
        demo_hr = st.slider("True Heart Rate (BPM)", 55.0, 110.0, 72.0, 1.0)
    df_raw = generate_demo_rppg_dataframe(
        duration=demo_dur, fs=demo_fs, resp_bpm=demo_resp, hr_bpm=demo_hr
    )
    dataset_label = f"Demo Sintetis (Resp={demo_resp:.1f} BPM, HR={demo_hr:.0f} BPM)"

st.sidebar.divider()
chart_engine = st.sidebar.radio(
    "Mode Grafik",
    ["Plotly (Interaktif)", "Matplotlib (Laporan/Colab)"],
    index=0,
    help="Plotly mendukung zoom & hover nilai frekuensi; Matplotlib menghasilkan gaya grafik identik dengan Colab.",
)

# ==================== HEADER ====================
st.title("Analisis PDR (Respiratory Rate) Berbasis DWT Manual")
st.caption(
    "Implementasi manual **Algoritma Mallat (*à trous*)**, Filter Bank $Q_j(f)$, Kompensasi Delay $T_j = 2^{j-1} - 1$, FFT, dan Pemilihan Multi-ROI berbasis SQI."
)

if df_raw is None:
    st.info(
        "Unggah file CSV rPPG kamu (misalnya `Ilham_rppg_data_20261207_200010.csv`) melalui panel di sebelah kiri, "
        "atau pilih **Data Demo (Sintetis)** untuk melihat seluruh dashboard secara langsung."
    )
    st.markdown(
        """
        **Format kolom CSV yang didukung:**
        - `timestamp` (dalam detik)
        - Kolom ROI berakhiran `*_G_raw` (contoh: `A_forehead_G_raw`, `C_combined_G_raw`) — dideteksi otomatis.
        """
    )
    st.stop()

# ==================== PREPROCESSING ====================
try:
    meta = cached_preprocess(df_raw)
except Exception as exc:
    st.error(f"Gagal memproses file CSV: {exc}")
    st.stop()

fs: float = meta["fs"]
median_fs: float = meta["median_fs"]
duration: float = meta["duration"]
n_samples: int = meta["n_samples"]
t_uniform: np.ndarray = meta["t_uniform"]
roi_signals: Dict[str, np.ndarray] = meta["roi_signals"]
default_level: int = meta["default_level"]

if not meta["has_g_raw"]:
    st.warning(
        "Tidak ditemukan kolom berakhiran `*_G_raw`. Semua kolom numerik selain `timestamp` dipakai sebagai kanal sinyal."
    )

# ==================== SIDEBAR: PARAMETER ANALISIS ====================
st.sidebar.divider()
st.sidebar.subheader("Parameter Analisis")

roi_options = ["Auto (Terbaik & Terbersih)", "Bandingkan Semua ROI"] + list(
    roi_signals.keys()
)
mode_choice = st.sidebar.selectbox("Pilih Data / ROI", roi_options, index=0)

level_options = [4, 5, 6]
target_lvl = st.sidebar.selectbox(
    "Level DWT Target",
    level_options,
    index=level_options.index(default_level),
    help=f"Rekomendasi otomatis berdasarkan Fs ({fs:.2f} Hz): W{default_level}.",
)

max_dur_round = float(np.floor(duration * 100.0) / 100.0)
if max_dur_round <= 3.0:
    t_start, t_end = 0.0, duration
else:
    t_start, t_end = st.sidebar.slider(
        "Rentang Waktu / Trimming (detik)",
        min_value=0.0,
        max_value=max_dur_round,
        value=(0.0, max_dur_round),
        step=0.5,
        help="Potong bagian awal/akhir sinyal jika terdapat artifak gerakan atau efek tepi delay.",
    )

if t_end - t_start < 3.0:
    st.error("Rentang waktu terlalu pendek! Pilih minimal 3 detik pada slider di sidebar.")
    st.stop()

# ==================== HITUNG DWT & FILTER BANK ====================
h_coeff, g_coeff, freqs_resp, hw, gw, q_resp = cached_filter_bank(fs, MAX_LEVEL)
t_seg, seg_mask, results = cached_analyze_all_rois(
    roi_signals, t_uniform, t_start, t_end, fs, target_lvl
)
best_roi = max(results.keys(), key=lambda k: results[k]["sqi"])

selected_roi = (
    best_roi
    if mode_choice in ("Auto (Terbaik & Terbersih)", "Bandingkan Semua ROI")
    else mode_choice
)
sel_res = results[selected_roi]

# ==================== KPI METRICS BAR ====================
st.caption(
    f"**Dataset:** `{dataset_label}` · **Sampel:** {n_samples:,} · "
    f"**Durasi:** {duration:.2f} dtk · **Segmen Aktif:** {t_start:.1f}s – {t_end:.1f}s"
)

r1c1, r1c2, r1c3 = st.columns(3)
r1c1.metric(
    "ROI Terpilih",
    selected_roi,
    "Otomatis (SQI Terbaik)" if selected_roi == best_roi else "Manual",
    delta_color="off",
)
r1c2.metric(
    "Respiratory Rate (PDR)",
    f"{sel_res['bpm']:.1f} BPM",
    f"Level W{target_lvl}",
    delta_color="off",
)
r1c3.metric(
    "Skor Kualitas (SQI)",
    f"{sel_res['sqi']:.1f}%",
    "Energi di pita napas",
    delta_color="off",
)

r2c1, r2c2, r2c3 = st.columns(3)
r2c1.metric(
    "Frekuensi Puncak",
    f"{sel_res['peak_f']:.3f} Hz",
    "Pita 0.1–0.4 Hz",
    delta_color="off",
)
r2c2.metric(
    "Fs Aktual",
    f"{fs:.2f} Hz",
    f"Median: {median_fs:.2f} Hz",
    delta_color="off",
)
r2c3.metric(
    "HR Referensi (W3)",
    f"{sel_res['hr_bpm']:.1f} BPM",
    f"Peak: {sel_res['hr_peak_f']:.2f} Hz",
    delta_color="off",
)

# ==================== TABS ====================
tab_pdr, tab_dwt, tab_filter, tab_raw = st.tabs(
    [
        "1. Multi-ROI & PDR",
        "2. DWT (W1–W6)",
        "3. Filter Bank Q_j(f)",
        "4. Data & Sinyal Mentah",
    ]
)

# ------------------------------------------------------------------
# TAB 1: MULTI-ROI & ESTIMASI PDR (Cell 8-9)
# ------------------------------------------------------------------
with tab_pdr:
    if mode_choice == "Bandingkan Semua ROI":
        st.subheader(
            f"Perbandingan Semua ROI — Level W{target_lvl} ({t_start:.1f}s – {t_end:.1f}s)"
        )
        comp_rows = []
        for name, res in results.items():
            comp_rows.append(
                {
                    "ROI": name,
                    "Peak Freq (Hz)": round(res["peak_f"], 4),
                    "Resp Rate (BPM)": round(res["bpm"], 2),
                    "Skor Kualitas SQI (%)": round(res["sqi"], 2),
                    "HR Ref W3 (BPM)": round(res["hr_bpm"], 1),
                    "Status": "TERBAIK" if name == best_roi else "",
                }
            )
        comp_df = pd.DataFrame(comp_rows).sort_values(
            by="Skor Kualitas SQI (%)", ascending=False
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Tabel Perbandingan ROI (CSV)",
            data=dataframe_to_csv_bytes(comp_df),
            file_name=f"perbandingan_roi_W{target_lvl}.csv",
            mime="text/csv",
        )

        if chart_engine.startswith("Plotly"):
            n_roi = len(results)
            fig = make_subplots(
                rows=n_roi,
                cols=2,
                subplot_titles=[
                    title
                    for name, res in results.items()
                    for title in (
                        f"{name} — DWT W{target_lvl} (SQI: {res['sqi']:.1f}%)",
                        f"FFT {name} | Peak: {res['peak_f']:.3f} Hz ({res['bpm']:.1f} BPM)",
                    )
                ],
                vertical_spacing=max(0.06, min(0.14, 0.35 / max(n_roi, 1))),
                horizontal_spacing=0.08,
            )
            for idx, (name, res) in enumerate(results.items(), start=1):
                color = "#27ae60" if name == best_roi else "#2980b9"
                fig.add_trace(
                    go.Scatter(
                        x=t_seg,
                        y=res["W_levels"][target_lvl],
                        mode="lines",
                        line=dict(color=color, width=1.6),
                        name=f"{name} W{target_lvl}",
                        showlegend=False,
                    ),
                    row=idx,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=res["freqs"],
                        y=res["mag"],
                        mode="lines",
                        line=dict(color="#c0392b", width=1.6),
                        name=f"FFT {name}",
                        showlegend=False,
                    ),
                    row=idx,
                    col=2,
                )
                fig.add_vrect(
                    x0=RESP_BAND[0],
                    x1=RESP_BAND[1],
                    fillcolor="rgba(39, 174, 96, 0.16)",
                    line_width=0,
                    row=idx,
                    col=2,
                )
                fig.add_vline(
                    x=res["peak_f"],
                    line_dash="dash",
                    line_color="black",
                    line_width=1.2,
                    row=idx,
                    col=2,
                )
                fig.update_xaxes(range=[0, 2.0], row=idx, col=2)
            fig.update_xaxes(title_text="Waktu (detik)", row=n_roi, col=1)
            fig.update_xaxes(title_text="Frekuensi (Hz)", row=n_roi, col=2)
            fig.update_layout(height=270 * n_roi, margin=dict(t=45, b=30, l=40, r=20))
            st.plotly_chart(fig, width="stretch")
        else:
            fig, axes = plt.subplots(
                len(results), 2, figsize=(13, 2.8 * len(results))
            )
            if len(results) == 1:
                axes = np.array([axes])
            for idx, (name, res) in enumerate(results.items()):
                color = "#27ae60" if name == best_roi else "#2980b9"
                axes[idx, 0].plot(t_seg, res["W_levels"][target_lvl], color=color, lw=1.3)
                axes[idx, 0].set_title(
                    f"{name} — DWT W{target_lvl} (SQI: {res['sqi']:.1f}%)"
                )
                axes[idx, 0].set_ylabel("Amplitudo")
                axes[idx, 0].grid(True, alpha=0.3)

                axes[idx, 1].plot(res["freqs"], res["mag"], color="#c0392b", lw=1.3)
                axes[idx, 1].axvspan(RESP_BAND[0], RESP_BAND[1], color="green", alpha=0.15)
                axes[idx, 1].axvline(res["peak_f"], color="black", ls="--", lw=1)
                axes[idx, 1].set_xlim(0, 2.0)
                axes[idx, 1].set_title(
                    f"FFT {name} | Peak: {res['peak_f']:.3f} Hz ({res['bpm']:.1f} BPM)"
                )
                axes[idx, 1].grid(True, alpha=0.3)
            axes[-1, 0].set_xlabel("Waktu (detik)")
            axes[-1, 1].set_xlabel("Frekuensi (Hz)")
            plt.tight_layout()
            st.pyplot(fig)
            st.download_button(
                "Download Grafik Perbandingan (PNG)",
                data=fig_to_png_bytes(fig),
                file_name=f"perbandingan_roi_W{target_lvl}.png",
                mime="image/png",
            )
            plt.close(fig)
    else:
        tag = " (Dipilih Otomatis — SQI Tertinggi)" if mode_choice == "Auto (Terbaik & Terbersih)" else ""
        st.subheader(f"Hasil Analisis PDR: {selected_roi}{tag}")

        raw_seg = roi_signals[selected_roi][seg_mask]
        f_raw, m_raw, _ = compute_fft_spectrum(raw_seg, fs)
        w3_sig = sel_res["W_levels"][3]
        f_w3, m_w3 = sel_res["f_w3"], sel_res["mag_w3"]
        w_pdr = sel_res["W_levels"][target_lvl]

        if chart_engine.startswith("Plotly"):
            fig = make_subplots(
                rows=3,
                cols=2,
                subplot_titles=(
                    f"Sinyal Input: {selected_roi} (Zero-Mean)",
                    "FFT Sinyal Input (Sebelum DWT)",
                    "DWT Level 3 (W3) — Pita Detak Jantung (HR)",
                    f"FFT W3 (Pita HR 0.75–2.5 Hz | Peak: {sel_res['hr_peak_f']:.3f} Hz / {sel_res['hr_bpm']:.1f} BPM)",
                    f"Sinyal Respirasi (PDR) — DWT Level {target_lvl} (W{target_lvl})",
                    f"FFT Respirasi (W{target_lvl}) | Peak: {sel_res['peak_f']:.3f} Hz ({sel_res['bpm']:.1f} BPM)",
                ),
                vertical_spacing=0.11,
                horizontal_spacing=0.08,
            )

            # Row 1: Raw Input
            fig.add_trace(
                go.Scatter(x=t_seg, y=raw_seg, mode="lines", line=dict(color="#34495e", width=1.4), showlegend=False),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=f_raw, y=m_raw, mode="lines", line=dict(color="#7f8c8d", width=1.4), showlegend=False),
                row=1, col=2,
            )
            fig.add_vrect(x0=RESP_BAND[0], x1=RESP_BAND[1], fillcolor="rgba(39, 174, 96, 0.16)", line_width=0, row=1, col=2)

            # Row 2: W3 (HR)
            fig.add_trace(
                go.Scatter(x=t_seg, y=w3_sig, mode="lines", line=dict(color="#e67e22", width=1.5), showlegend=False),
                row=2, col=1,
            )
            fig.add_trace(
                go.Scatter(x=f_w3, y=m_w3, mode="lines", line=dict(color="#e67e22", width=1.5), showlegend=False),
                row=2, col=2,
            )
            fig.add_vrect(x0=HR_BAND[0], x1=HR_BAND[1], fillcolor="rgba(230, 126, 34, 0.14)", line_width=0, row=2, col=2)

            # Row 3: PDR Target Level
            fig.add_trace(
                go.Scatter(x=t_seg, y=w_pdr, mode="lines", line=dict(color="#27ae60", width=2.0), showlegend=False),
                row=3, col=1,
            )
            fig.add_trace(
                go.Scatter(x=sel_res["freqs"], y=sel_res["mag"], mode="lines", line=dict(color="#c0392b", width=2.0), showlegend=False),
                row=3, col=2,
            )
            fig.add_vrect(x0=RESP_BAND[0], x1=RESP_BAND[1], fillcolor="rgba(39, 174, 96, 0.16)", line_width=0, row=3, col=2)
            fig.add_vline(x=sel_res["peak_f"], line_dash="dash", line_color="black", line_width=1.4, row=3, col=2)

            for r in (1, 2, 3):
                fig.update_xaxes(range=[0, 2.5], row=r, col=2)
            fig.update_xaxes(title_text="Waktu (detik)", row=3, col=1)
            fig.update_xaxes(title_text="Frekuensi (Hz)", row=3, col=2)
            fig.update_layout(height=780, margin=dict(t=45, b=35, l=45, r=20))
            st.plotly_chart(fig, width="stretch")
        else:
            fig, axes = plt.subplots(3, 2, figsize=(13, 7.8))
            axes[0, 0].plot(t_seg, raw_seg, color="#34495e", lw=1.1)
            axes[0, 0].set_title(f"Sinyal Input: {selected_roi}")
            axes[0, 0].set_ylabel("Amp")
            axes[0, 0].grid(True, alpha=0.3)

            axes[0, 1].plot(f_raw, m_raw, color="#7f8c8d", lw=1.1)
            axes[0, 1].axvspan(RESP_BAND[0], RESP_BAND[1], color="green", alpha=0.15)
            axes[0, 1].set_xlim(0, 2.5)
            axes[0, 1].set_title("FFT Sinyal Input (Sebelum DWT)")
            axes[0, 1].grid(True, alpha=0.3)

            axes[1, 0].plot(t_seg, w3_sig, color="#e67e22", lw=1.2)
            axes[1, 0].set_title("DWT Level 3 (W3) — Pita Detak Jantung (HR)")
            axes[1, 0].set_ylabel("Amp")
            axes[1, 0].grid(True, alpha=0.3)

            axes[1, 1].plot(f_w3, m_w3, color="#e67e22", lw=1.2)
            axes[1, 1].axvspan(HR_BAND[0], HR_BAND[1], color="orange", alpha=0.12)
            axes[1, 1].set_xlim(0, 2.5)
            axes[1, 1].set_title("FFT W3 (Pita HR 0.75–2.5 Hz)")
            axes[1, 1].grid(True, alpha=0.3)

            axes[2, 0].plot(t_seg, w_pdr, color="#27ae60", lw=1.6)
            axes[2, 0].set_title(
                f"Sinyal Respirasi (PDR) — DWT Level {target_lvl} (W{target_lvl})"
            )
            axes[2, 0].set_xlabel("Waktu (detik)")
            axes[2, 0].set_ylabel("Amp")
            axes[2, 0].grid(True, alpha=0.3)

            axes[2, 1].plot(sel_res["freqs"], sel_res["mag"], color="#c0392b", lw=1.6)
            axes[2, 1].axvspan(RESP_BAND[0], RESP_BAND[1], color="green", alpha=0.15)
            axes[2, 1].axvline(
                sel_res["peak_f"],
                color="black",
                ls="--",
                lw=1.2,
                label=f"Peak: {sel_res['peak_f']:.3f} Hz ({sel_res['bpm']:.1f} BPM)",
            )
            axes[2, 1].set_xlim(0, 2.5)
            axes[2, 1].set_title(f"FFT Respirasi (W{target_lvl})")
            axes[2, 1].set_xlabel("Frekuensi (Hz)")
            axes[2, 1].legend()
            axes[2, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig)
            st.download_button(
                "Download Grafik Analisis PDR (PNG)",
                data=fig_to_png_bytes(fig),
                file_name=f"pdr_{selected_roi}_W{target_lvl}.png",
                mime="image/png",
            )
            plt.close(fig)

        # Ringkasan singkat semua ROI di bawah untuk referensi cepat
        with st.expander("Lihat Skor SQI & BPM Semua ROI"):
            mini_rows = [
                {
                    "ROI": name,
                    "Peak Freq (Hz)": round(r["peak_f"], 4),
                    "Resp Rate (BPM)": round(r["bpm"], 2),
                    "SQI (%)": round(r["sqi"], 2),
                    "Terpilih": "Ya" if name == selected_roi else "",
                }
                for name, r in results.items()
            ]
            mini_df = pd.DataFrame(mini_rows).sort_values(
                by="SQI (%)", ascending=False
            )
            st.dataframe(mini_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------
# TAB 2: DEKOMPOSISI DWT W1-W6 (Cell 4-7)
# ------------------------------------------------------------------
with tab_dwt:
    st.subheader(
        f"Hasil Dekomposisi DWT Manual (W1–W{MAX_LEVEL}) & Spektrum FFT — ROI: {selected_roi}"
    )
    level_summary = summarize_all_dwt_levels(sel_res["W_levels"], fs, MAX_LEVEL)

    summary_table = pd.DataFrame(
        [
            {
                "Level": f"W{item['level']}",
                "Delay T_j (sampel)": (2 ** (item["level"] - 1)) - 1,
                "Peak Global (Hz)": round(item["peak_global_hz"], 4),
                "Peak Global (BPM)": round(item["peak_global_bpm"], 1),
                "Peak Pita Napas (Hz)": round(item["peak_resp_hz"], 4),
                "Resp Rate (BPM)": round(item["resp_bpm"], 1),
                "SQI Napas (%)": round(item["sqi_pct"], 1),
            }
            for item in level_summary
        ]
    )
    st.dataframe(summary_table, width="stretch", hide_index=True)

    if chart_engine.startswith("Plotly"):
        fig = make_subplots(
            rows=MAX_LEVEL,
            cols=2,
            subplot_titles=[
                t
                for item in level_summary
                for t in (
                    f"Domain Waktu — W{item['level']}",
                    f"FFT W{item['level']} | Peak Global: {item['peak_global_hz']:.3f} Hz ({item['peak_global_bpm']:.1f} BPM)",
                )
            ],
            vertical_spacing=0.05,
            horizontal_spacing=0.08,
        )
        for item in level_summary:
            j = item["level"]
            w_sig = sel_res["W_levels"][j] - np.mean(sel_res["W_levels"][j])
            fig.add_trace(
                go.Scatter(
                    x=t_seg,
                    y=w_sig,
                    mode="lines",
                    line=dict(color="#1f77b4", width=1.3),
                    showlegend=False,
                ),
                row=j,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=item["freqs"],
                    y=item["mag"],
                    mode="lines",
                    line=dict(color="#d62728", width=1.3),
                    showlegend=False,
                ),
                row=j,
                col=2,
            )
            fig.add_vrect(
                x0=RESP_BAND[0],
                x1=RESP_BAND[1],
                fillcolor="rgba(39, 174, 96, 0.16)",
                line_width=0,
                row=j,
                col=2,
            )
            fig.update_xaxes(range=[0, 3.0], row=j, col=2)
        fig.update_xaxes(title_text="Waktu (detik)", row=MAX_LEVEL, col=1)
        fig.update_xaxes(title_text="Frekuensi (Hz)", row=MAX_LEVEL, col=2)
        fig.update_layout(height=230 * MAX_LEVEL, margin=dict(t=45, b=30, l=45, r=20))
        st.plotly_chart(fig, width="stretch")
    else:
        fig, axes = plt.subplots(MAX_LEVEL, 2, figsize=(14, 2.4 * MAX_LEVEL))
        fig.suptitle(
            f"Hasil Dekomposisi DWT Manual (W1–W{MAX_LEVEL}) & Spektrum FFT ({selected_roi})",
            fontsize=13,
            y=1.01,
        )
        for item in level_summary:
            j = item["level"]
            w_sig = sel_res["W_levels"][j] - np.mean(sel_res["W_levels"][j])
            axes[j - 1, 0].plot(t_seg, w_sig, color="#1f77b4", lw=1.1)
            axes[j - 1, 0].set_ylabel(f"W{j} (Amp)")
            axes[j - 1, 0].grid(True, alpha=0.3)
            if j == 1:
                axes[j - 1, 0].set_title("Domain Waktu (DWT Detail)")
            if j == MAX_LEVEL:
                axes[j - 1, 0].set_xlabel("Waktu (detik)")

            axes[j - 1, 1].plot(item["freqs"], item["mag"], color="#d62728", lw=1.1)
            axes[j - 1, 1].axvspan(RESP_BAND[0], RESP_BAND[1], color="green", alpha=0.15)
            axes[j - 1, 1].set_xlim(0, 3.0)
            axes[j - 1, 1].set_ylabel("Magnitudo")
            axes[j - 1, 1].grid(True, alpha=0.3)
            axes[j - 1, 1].text(
                0.98,
                0.80,
                f"Peak: {item['peak_global_hz']:.3f} Hz ({item['peak_global_bpm']:.1f} BPM)",
                transform=axes[j - 1, 1].transAxes,
                ha="right",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )
            if j == 1:
                axes[j - 1, 1].set_title("Domain Frekuensi (FFT) | Hijau = 0.1–0.4 Hz")
            if j == MAX_LEVEL:
                axes[j - 1, 1].set_xlabel("Frekuensi (Hz)")
        plt.tight_layout()
        st.pyplot(fig)
        st.download_button(
            "Download Grafik DWT W1–W6 (PNG)",
            data=fig_to_png_bytes(fig),
            file_name=f"dwt_W1_W6_{selected_roi}.png",
            mime="image/png",
        )
        plt.close(fig)

# ------------------------------------------------------------------
# TAB 3: FILTER BANK Q_j(f) (Cell 2-3)
# ------------------------------------------------------------------
with tab_filter:
    st.subheader(f"Koefisien Filter Manual & Respons Frekuensi Q_j(f) (Fs = {fs:.2f} Hz)")

    col_eq, col_tbl = st.columns([1.2, 1.0])
    with col_eq:
        st.markdown("**Persamaan Filter Wavelet (Mallat-Zhong Spline Kubik):**")
        st.latex(
            r"h[n] = \frac{1}{8}\bigl(\delta[n-1] + 3\delta[n] + 3\delta[n+1] + \delta[n+2]\bigr)"
        )
        st.latex(r"g[n] = -2\bigl(\delta[n] - \delta[n+1]\bigr)")
        st.latex(r"Q_j(\omega) = G(2^{j-1}\omega)\prod_{m=0}^{j-2} H(2^m \omega)")
    with col_tbl:
        coeff_df = pd.DataFrame(
            {
                "Indeks n": N_IDX,
                "Low-Pass h[n]": [h_coeff[n] for n in N_IDX],
                "High-Pass g[n]": [g_coeff[n] for n in N_IDX],
            }
        )
        st.markdown("**Tabel Koefisien Filter:**")
        st.dataframe(coeff_df, width="stretch", hide_index=True)

    max_f_zoom = st.slider(
        "Batas Zoom Frekuensi Grafik (Hz)",
        min_value=1.0,
        max_value=float(round(fs / 2.0, 1)),
        value=min(3.0, float(round(fs / 2.0, 1))),
        step=0.5,
    )

    if chart_engine.startswith("Plotly"):
        fig = go.Figure()
        for j in range(1, MAX_LEVEL + 1):
            fig.add_trace(
                go.Scatter(
                    x=freqs_resp,
                    y=q_resp[j],
                    mode="lines",
                    name=f"Q{j}(f)",
                    line=dict(width=2.4 if j == target_lvl else 1.5),
                )
            )
        fig.add_vrect(
            x0=RESP_BAND[0],
            x1=RESP_BAND[1],
            fillcolor="rgba(39, 174, 96, 0.16)",
            line_width=0,
            annotation_text="Pita Respirasi (0.1–0.4 Hz)",
            annotation_position="top right",
        )
        fig.update_xaxes(range=[0, max_f_zoom], title_text="Frekuensi (Hz)")
        fig.update_yaxes(title_text="Magnitudo |Q_j(f)|")
        fig.update_layout(
            title=f"Respons Frekuensi Filter Bank Q_j(f) Manual (Fs = {fs:.2f} Hz)",
            height=430,
            margin=dict(t=50, b=40, l=45, r=20),
        )
        st.plotly_chart(fig, width="stretch")
    else:
        fig, ax = plt.subplots(figsize=(12, 4.2))
        for j in range(1, MAX_LEVEL + 1):
            ax.plot(
                freqs_resp,
                q_resp[j],
                label=f"Q{j}(f)",
                lw=2.2 if j == target_lvl else 1.4,
            )
        ax.axvspan(
            RESP_BAND[0],
            RESP_BAND[1],
            color="green",
            alpha=0.15,
            label="Pita Respirasi (0.1–0.4 Hz)",
        )
        ax.set_xlim(0, max_f_zoom)
        ax.set_title(f"Respons Frekuensi Filter Bank Q_j(f) Manual (Fs = {fs:.2f} Hz)")
        ax.set_xlabel("Frekuensi (Hz)")
        ax.set_ylabel("Magnitudo |Q_j(f)|")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.download_button(
            "Download Grafik Filter Bank Q_j(f) (PNG)",
            data=fig_to_png_bytes(fig),
            file_name="filter_bank_Qj.png",
            mime="image/png",
        )
        plt.close(fig)

# ------------------------------------------------------------------
# TAB 4: INSPEKSI DATA & SINYAL MENTAH (Cell 0-1)
# ------------------------------------------------------------------
with tab_raw:
    st.subheader("Inspeksi Sampling Rate (Fs), Jitter FPS & Sinyal Input Mentah")
    dt_arr: np.ndarray = meta["dt"]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Jumlah Sampel", f"{n_samples:,}")
    s2.metric("Durasi Total", f"{duration:.2f} dtk")
    s3.metric("dt Rata-rata", f"{np.mean(dt_arr)*1000:.2f} ms")
    s4.metric("Std Jitter dt", f"{np.std(dt_arr)*1000:.2f} ms")

    inspect_roi = st.selectbox(
        "Pilih Kanal Sinyal Input untuk Ditampilkan",
        list(roi_signals.keys()),
        index=list(roi_signals.keys()).index(selected_roi),
    )

    if chart_engine.startswith("Plotly"):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=t_uniform,
                y=roi_signals[inspect_roi],
                mode="lines",
                line=dict(color="#2c3e50", width=1.4),
                name=inspect_roi,
            )
        )
        fig.update_layout(
            title=f"Sinyal Input: {inspect_roi} (Uniform Resampled, Zero-Mean, Fs = {fs:.2f} Hz)",
            xaxis_title="Waktu (detik)",
            yaxis_title="Amplitudo",
            height=360,
            margin=dict(t=50, b=40, l=45, r=20),
        )
        st.plotly_chart(fig, width="stretch")
    else:
        fig, ax = plt.subplots(figsize=(12, 3.6))
        ax.plot(t_uniform, roi_signals[inspect_roi], color="#2c3e50", lw=1.2)
        ax.set_title(
            f"Sinyal Input: {inspect_roi} (Zero-Mean, Fs = {fs:.2f} Hz)"
        )
        ax.set_xlabel("Waktu (detik)")
        ax.set_ylabel("Amplitudo")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Preview 20 Baris Pertama Data CSV"):
        st.dataframe(df_raw.head(20), width="stretch")
