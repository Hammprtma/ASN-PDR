# PDR Analyzer — Streamlit App (DWT Mallat Manual)

Aplikasi Streamlit untuk mengekstrak **Respiratory Rate / PDR (*Photoplethysmography-Derived Respiration*)** dari data sinyal rPPG kamera (`.csv`) menggunakan implementasi **manual Discrete Wavelet Transform (Algoritma Mallat / *à trous*)**.

## Fitur Utama
- **Upload CSV / Auto-detect CSV lokal / Data Demo Sintetis**
- **Uniform Resampling & Zero-Mean** untuk mengatasi jitter FPS kamera
- **Filter Bank Manual $h[n], g[n], Q_j(f)$** (Wavelet Mallat-Zhong Spline Kubik)
- **Dekomposisi DWT Manual ($W_1$–$W_6$)** dengan *edge clamping* dan kompensasi delay $T_j = 2^{j-1} - 1$
- **Multi-ROI Auto-Selection** berbasis **SQI (*Signal Quality Index*)** di pita respirasi 0,1–0,4 Hz
- **Dua Mode Grafik**: Plotly (Interaktif zoom/hover) & Matplotlib (Gaya laporan/Colab + export PNG)

## Cara Menjalankan
1. Klik dua kali `run.bat`, **atau**
2. Jalankan lewat PowerShell di folder ini:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

*(Tips: Kamu bisa meletakkan file `Ilham_rppg_data_20261207_200010.csv` langsung di folder ini agar otomatis muncul di pilihan **File CSV di Folder Project**, atau langsung drag & drop lewat menu **Upload CSV**.)*
