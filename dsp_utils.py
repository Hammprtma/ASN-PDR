"""
Modul Pemrosesan Sinyal Manual untuk Ekstraksi PDR (Photoplethysmography-Derived Respiration)
menggunakan Discrete Wavelet Transform (Algoritma Mallat / à trous).

Seluruh persamaan filter h[n], g[n], respons frekuensi Q_j(f), kompensasi delay T_j,
serta perhitungan FFT & SQI dipertahankan sesuai implementasi manual notebook Colab.
"""

from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

N_IDX = [-2, -1, 0, 1]
RESP_BAND = (0.1, 0.4)
HR_BAND = (0.75, 2.5)


def dirac(x: int) -> float:
    """Fungsi Impuls Dirac diskrit."""
    return 1.0 if x == 0 else 0.0


def init_mallat_filters() -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Inisiasi manual koefisien filter Low-Pass h[n] dan High-Pass g[n]
    untuk indeks n = -2, -1, 0, 1 (Wavelet Spline Kubik Mallat-Zhong).
    """
    h: Dict[int, float] = {}
    g: Dict[int, float] = {}
    for n in N_IDX:
        h[n] = (1.0 / 8.0) * (
            dirac(n - 1) + 3.0 * dirac(n) + 3.0 * dirac(n + 1) + dirac(n + 2)
        )
        g[n] = -2.0 * (dirac(n) - dirac(n + 1))
    return h, g


def compute_hg_at_freq(
    f_val: np.ndarray | float,
    fs_val: float,
    h: Dict[int, float],
    g: Dict[int, float],
) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Menghitung magnitudo DTFT manual |H(w)| dan |G(w)| pada frekuensi f_val."""
    re_h = np.zeros_like(f_val, dtype=float)
    im_h = np.zeros_like(f_val, dtype=float)
    re_g = np.zeros_like(f_val, dtype=float)
    im_g = np.zeros_like(f_val, dtype=float)

    for k in N_IDX:
        angle = k * 2.0 * np.pi * f_val / fs_val
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        re_h = re_h + h[k] * cos_a
        im_h = im_h - h[k] * sin_a
        re_g = re_g + g[k] * cos_a
        im_g = im_g - g[k] * sin_a

    return np.sqrt(re_h**2 + im_h**2), np.sqrt(re_g**2 + im_g**2)


def compute_filter_bank(
    fs: float,
    h: Dict[int, float],
    g: Dict[int, float],
    max_level: int = 6,
    num_freq: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Menghitung respons frekuensi manual H(w), G(w), dan Filter Bank ekuivalen Q_j(f):
    Q_j(w) = G(2^(j-1)*w) * H(2^(j-2)*w) * ... * H(w)
    """
    freqs_resp = np.linspace(0.0, fs / 2.0, num_freq)
    hw, gw = compute_hg_at_freq(freqs_resp, fs, h, g)
    q_resp = np.zeros((max_level + 1, num_freq), dtype=float)

    for j in range(1, max_level + 1):
        _, g_val = compute_hg_at_freq((2 ** (j - 1)) * freqs_resp, fs, h, g)
        q_val = g_val.copy()
        for m in range(j - 1):
            h_val, _ = compute_hg_at_freq((2**m) * freqs_resp, fs, h, g)
            q_val *= h_val
        q_resp[j] = q_val

    return freqs_resp, hw, gw, q_resp


def mallat_dwt_manual(
    x: np.ndarray,
    h_coeff: Dict[int, float],
    g_coeff: Dict[int, float],
    max_level: int = 6,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Implementasi manual Discrete Wavelet Transform (Algoritma Mallat / à trous):
        S_{2^j}f[n] = sum_k h[k] * S_{2^{j-1}}f[n - 2^(j-1)*k]
        W_{2^j}f[n] = sum_k g[k] * S_{2^{j-1}}f[n - 2^(j-1)*k]

    Menggunakan clamping indeks tepi [0, N-1] dan kompensasi delay T_j = 2^(j-1) - 1.
    """
    n_len = len(x)
    n_arange = np.arange(n_len)
    s_levels: Dict[int, np.ndarray] = {0: np.asarray(x, dtype=float)}
    w_aligned: Dict[int, np.ndarray] = {}

    for j in range(1, max_level + 1):
        step = 2 ** (j - 1)
        delay_tj = (2 ** (j - 1)) - 1
        s_prev = s_levels[j - 1]
        s_curr = np.zeros(n_len, dtype=float)
        w_curr = np.zeros(n_len, dtype=float)

        for k in h_coeff:
            idx = np.clip(n_arange - step * k, 0, n_len - 1)
            s_curr += h_coeff[k] * s_prev[idx]
            w_curr += g_coeff[k] * s_prev[idx]

        s_levels[j] = s_curr

        w_shift = np.zeros(n_len, dtype=float)
        if 0 < delay_tj < n_len:
            w_shift[:-delay_tj] = w_curr[delay_tj:]
        else:
            w_shift = w_curr.copy()
        w_aligned[j] = w_shift

    return s_levels, w_aligned


def compute_fft_spectrum(
    signal: np.ndarray, fs: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung spektrum FFT (dengan zero-mean, Hann window, dan zero-padding 4x)."""
    sig_zm = signal - np.mean(signal)
    n_fft = max(2048, len(sig_zm) * 4)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(sig_zm * np.hanning(len(sig_zm)), n=n_fft))
    psd = mag**2
    return freqs, mag, psd


def preprocess_dataframe(df: pd.DataFrame) -> Dict[str, object]:
    """
    Mengekstrak metadata timestamp, menghitung Fs aktual & median,
    membuat sumbu waktu uniform, serta mendeteksi otomatis seluruh kanal ROI (*_G_raw).
    """
    if "timestamp" not in df.columns:
        raise ValueError("Kolom 'timestamp' tidak ditemukan pada file CSV.")

    ts = df["timestamp"].to_numpy(dtype=float)
    if len(ts) < 16:
        raise ValueError("Jumlah sampel terlalu sedikit (minimal 16 sampel).")

    t_rel = ts - ts[0]
    dt = np.diff(ts)
    valid_dt = dt[dt > 0]
    if len(valid_dt) == 0:
        raise ValueError("Nilai 'timestamp' tidak meningkat (dt <= 0).")

    fs = float(1.0 / np.mean(dt))
    median_fs = float(1.0 / np.median(dt))
    duration = float(t_rel[-1])
    n_samples = len(df)
    t_uniform = np.linspace(0.0, duration, n_samples)

    roi_signals: Dict[str, np.ndarray] = {}
    g_raw_cols = [c for c in df.columns if c.endswith("_G_raw")]

    if g_raw_cols:
        for col in g_raw_cols:
            label = col.replace("_G_raw", "")
            sig = np.interp(t_uniform, t_rel, df[col].to_numpy(dtype=float))
            roi_signals[label] = sig - np.mean(sig)

        indiv_keys = [k for k in roi_signals if "combined" not in k.lower()]
        if len(indiv_keys) > 1 and not any("combined" in k.lower() for k in roi_signals):
            roi_signals["Combined_Avg"] = np.mean(
                [roi_signals[k] for k in indiv_keys], axis=0
            )
    else:
        # Fallback jika CSV tidak memakai akhiran '_G_raw': ambil semua kolom numerik selain timestamp
        num_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c != "timestamp"
        ]
        if not num_cols:
            raise ValueError(
                "Tidak ditemukan kolom sinyal '*_G_raw' maupun kolom numerik lain."
            )
        for col in num_cols:
            sig = np.interp(t_uniform, t_rel, df[col].to_numpy(dtype=float))
            roi_signals[col] = sig - np.mean(sig)

    return {
        "n_samples": n_samples,
        "duration": duration,
        "fs": fs,
        "median_fs": median_fs,
        "dt": dt,
        "t_rel": t_rel,
        "t_uniform": t_uniform,
        "roi_signals": roi_signals,
        "has_g_raw": bool(g_raw_cols),
        "default_level": 5 if fs < 25.0 else 6,
    }


def analyze_roi(
    sig_segment: np.ndarray,
    fs_val: float,
    target_lvl: int,
    h: Dict[int, float],
    g: Dict[int, float],
    max_level: int = 6,
) -> Dict[str, object]:
    """
    Menjalankan DWT manual pada segmen ROI, menghitung FFT, SQI di pita respirasi
    (0.1-0.4 Hz), frekuensi puncak, dan estimasi Respiratory Rate (BPM).
    """
    sig_zm = sig_segment - np.mean(sig_segment)
    s_lvls, w_lvls = mallat_dwt_manual(sig_zm, h, g, max_level=max_level)

    freqs, mag, psd = compute_fft_spectrum(w_lvls[target_lvl], fs_val)
    resp_mask = (freqs >= RESP_BAND[0]) & (freqs <= RESP_BAND[1])
    sqi_score = float((np.sum(psd[resp_mask]) / (np.sum(psd) + 1e-12)) * 100.0)
    peak_f = float(freqs[resp_mask][np.argmax(mag[resp_mask])])
    bpm = float(peak_f * 60.0)

    # Estimasi HR referensi dari W3 (0.75-2.5 Hz)
    f_w3, mag_w3, _ = compute_fft_spectrum(w_lvls[3], fs_val)
    hr_mask = (f_w3 >= HR_BAND[0]) & (f_w3 <= HR_BAND[1])
    hr_peak_f = float(f_w3[hr_mask][np.argmax(mag_w3[hr_mask])]) if np.any(hr_mask) else 0.0
    hr_bpm = float(hr_peak_f * 60.0)

    return {
        "S_levels": s_lvls,
        "W_levels": w_lvls,
        "freqs": freqs,
        "mag": mag,
        "psd": psd,
        "peak_f": peak_f,
        "bpm": bpm,
        "sqi": sqi_score,
        "f_w3": f_w3,
        "mag_w3": mag_w3,
        "hr_peak_f": hr_peak_f,
        "hr_bpm": hr_bpm,
    }


def summarize_all_dwt_levels(
    w_levels: Dict[int, np.ndarray], fs_val: float, max_level: int = 6
) -> List[Dict[str, object]]:
    """Menghitung ringkasan spektrum FFT (puncak global & pita respirasi) untuk W1..W6."""
    summary: List[Dict[str, object]] = []
    for j in range(1, max_level + 1):
        freqs, mag, psd = compute_fft_spectrum(w_levels[j], fs_val)
        peak_global = float(freqs[np.argmax(mag)])
        resp_mask = (freqs >= RESP_BAND[0]) & (freqs <= RESP_BAND[1])
        peak_resp_f = float(freqs[resp_mask][np.argmax(mag[resp_mask])])
        sqi = float((np.sum(psd[resp_mask]) / (np.sum(psd) + 1e-12)) * 100.0)
        summary.append(
            {
                "level": j,
                "freqs": freqs,
                "mag": mag,
                "peak_global_hz": peak_global,
                "peak_global_bpm": peak_global * 60.0,
                "peak_resp_hz": peak_resp_f,
                "resp_bpm": peak_resp_f * 60.0,
                "sqi_pct": sqi,
            }
        )
    return summary


def generate_demo_rppg_dataframe(
    duration: float = 45.0,
    fs: float = 30.0,
    resp_bpm: float = 15.0,
    hr_bpm: float = 72.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Membuat dataset rPPG sintetis realistis (dengan jitter FPS ringan & 3 ROI berbeda kualitas)
    untuk demo aplikasi saat user belum mengunggah file CSV.
    """
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    # Simulasi jitter timestamp webcam (+/- 2 ms)
    dt_ideal = 1.0 / fs
    dt_jitter = np.clip(rng.normal(dt_ideal, 0.002, size=n - 1), dt_ideal * 0.5, dt_ideal * 1.8)
    ts = np.concatenate([[0.0], np.cumsum(dt_jitter)])

    f_resp = resp_bpm / 60.0  # Hz (mis. 0.25 Hz = 15 BPM)
    f_hr = hr_bpm / 60.0  # Hz (mis. 1.20 Hz = 72 BPM)

    resp_wave = 1.8 * np.sin(2.0 * np.pi * f_resp * ts + 0.3)
    hr_wave = 1.1 * np.sin(2.0 * np.pi * f_hr * ts) + 0.35 * np.sin(4.0 * np.pi * f_hr * ts)
    baseline_drift = 0.4 * np.sin(2.0 * np.pi * 0.03 * ts)

    forehead = 128.0 + resp_wave + 0.9 * hr_wave + baseline_drift + rng.normal(0, 0.35, n)
    cheek_left = 122.0 + 0.85 * resp_wave + 1.0 * hr_wave + rng.normal(0, 0.65, n)
    cheek_right = 124.0 + 0.55 * resp_wave + 1.2 * hr_wave + rng.normal(0, 1.05, n)
    combined = (forehead + cheek_left + cheek_right) / 3.0

    return pd.DataFrame(
        {
            "timestamp": ts,
            "A_forehead_G_raw": forehead,
            "B_cheek_left_G_raw": cheek_left,
            "B_cheek_right_G_raw": cheek_right,
            "C_combined_G_raw": combined,
        }
    )


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Konversi DataFrame ke bytes UTF-8 untuk tombol download Streamlit."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
