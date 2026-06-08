import streamlit as st
import os
import sys
import pandas as pd
from PIL import Image

# Setup path agar bisa import modul di folder src
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import konfigurasi dan fungsi dari src
from config import OUTPUT_DIR, ALPHA_SS, DELTA_QIM, MODEL_PATHS, REPORT_DIRS, SECRET_KEY
import importlib

# Perbaikan penamaan modul karena diawali dengan angka
stego_encoder_ai     = importlib.import_module("3_stego_encoder")
stego_encoder_non_ai = importlib.import_module("3b_stego_encoder_non_ai")
train_models         = importlib.import_module("2_train_models")
attack_sim           = importlib.import_module("4_attack_sim")
stego_decoder        = importlib.import_module("5_stego_decoder")
benchmarking         = importlib.import_module("6_benchmarking")
chained_attack       = importlib.import_module("4b_chained_attack")

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Stego Testing Kit",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .main-header {
        font-size: 36px;
        font-weight: bold;
        color: #2E86C1;
        text-align: center;
        margin-bottom: 30px;
    }
    .mode-ai {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 12px;
        font-size: 14px;
    }
    .mode-nonai {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 12px;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🔐 AI Hybrid Video Steganography Dashboard</div>', unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.header("⚙️ Pengaturan Global")

# Cari folder-folder sesi yang sudah ada di OUTPUT_DIR
existing_sessions = []
if os.path.exists(OUTPUT_DIR):
    existing_sessions = [d for d in os.listdir(OUTPUT_DIR) if os.path.isdir(os.path.join(OUTPUT_DIR, d))]

# Opsi untuk buat baru atau pilih yang lama
session_mode = st.sidebar.radio("Mode Pengelolaan Sesi:", ["Buat Sesi Baru", "Pilih Sesi Sebelumnya"])

if session_mode == "Buat Sesi Baru":
    session_name = st.sidebar.text_input("Ketik Nama Sesi Baru:", value="Testing_Web_1")
else:
    if len(existing_sessions) > 0:
        session_name = st.sidebar.selectbox("Pilih Folder Sesi:", existing_sessions)
    else:
        st.sidebar.warning("Belum ada folder output sebelumnya.")
        session_name = "Testing_Web_1"

st.sidebar.markdown("---")

# --- MODE ENCODER (AI vs Non-AI) ---
st.sidebar.markdown("### 🧠 Mode Penyisipan")
mode_encoder = st.sidebar.radio(
    "Pilih Metode Seleksi Frame:",
    ["🟢 AI — Gradient Boosting (Adaptif)", "🔴 Non-AI — Sekuensial (Naif)"],
    key="mode_encoder",
    help="Mode AI menggunakan Machine Learning untuk memilih frame terbaik. "
         "Mode Non-AI menyisipkan langsung ke frame pertama secara berurutan tanpa analisis kualitas."
)

# Tentukan sesi & direktori aktif berdasarkan mode yang dipilih
if "Non-AI" in mode_encoder:
    active_session     = session_name + "_Non_AI"
    active_session_dir = os.path.join(OUTPUT_DIR, active_session)
    st.sidebar.markdown(
        f'<div class="mode-nonai">🔴 <b>Non-AI Mode Aktif</b><br>Sesi Output → <code>{active_session}</code></div>',
        unsafe_allow_html=True
    )
else:
    active_session     = session_name
    active_session_dir = os.path.join(OUTPUT_DIR, active_session)
    st.sidebar.markdown(
        f'<div class="mode-ai">🟢 <b>AI Mode Aktif</b><br>Sesi Output → <code>{active_session}</code></div>',
        unsafe_allow_html=True
    )

st.sidebar.markdown("---")
st.sidebar.info(
    "Pastikan setiap sesi pengujian menggunakan nama sesi yang berbeda "
    "agar file output tidak saling tertimpa."
)

# ==============================================================================
# TABS UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Model AI & Data",
    "🎥 Stego Encoder",
    "⚔️ Attack Simulator",
    "🔍 Decoder & Benchmark",
    "📈 Perbandingan AI vs Non-AI"
])


# ------------------------------------------------------------------------------
# TAB 1: MODEL AI & DATA
# ------------------------------------------------------------------------------
with tab1:
    st.header("Ringkasan Model AI (Perbandingan 4 Algoritma)")

    # --- Selectbox: Pilih model yang ingin dilihat laporannya ---
    AI_MODEL_OPTIONS = list(MODEL_PATHS.keys())
    selected_view_model = st.selectbox(
        "🔍 Pilih Model untuk Dilihat Laporannya:",
        AI_MODEL_OPTIONS,
        key="view_model_select"
    )
    report_dir_view = REPORT_DIRS[selected_view_model]

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Feature Importance
    with col1:
        st.subheader("Feature Importance")
        fi_path = os.path.join(report_dir_view, "feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
        else:
            st.warning(f"Grafik Feature Importance belum ada untuk **{selected_view_model}**.\n"
                       f"Klik tombol 'Latih Ulang Semua Model' di bawah.")

    # Confusion Matrix
    with col2:
        st.subheader("Confusion Matrix")
        cm_path = os.path.join(report_dir_view, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.warning(f"Grafik Confusion Matrix belum ada untuk **{selected_view_model}**.")

    # CV Score
    cv_path = os.path.join(report_dir_view, "cv_scores.png")
    if os.path.exists(cv_path):
        st.markdown("---")
        st.subheader("Cross-Validation Score per Fold")
        st.image(cv_path, use_container_width=True)

    # Model Summary teks
    st.markdown("---")
    st.subheader("Laporan Performa Training")
    summary_path = os.path.join(report_dir_view, "training_summary.txt")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            st.text(f.read())
    else:
        st.warning(f"File laporan untuk **{selected_view_model}** tidak ditemukan.")

    # --- Tombol Training Ulang ---
    st.markdown("---")
    st.subheader("⚙️ Latih Ulang Semua Model")
    st.info("Tombol ini akan melatih ulang semua 4 model dari awal menggunakan dataset yang sama. "
            "Proses ini memakan waktu beberapa menit (SVM paling lambat).")
    if st.button("🔄 Latih Ulang Semua Model (GB + RF + SVM + DT)", key="btn_retrain"):
        with st.spinner("Sedang melatih semua model... Harap tunggu (mungkin 3–10 menit)."):
            try:
                success = train_models.run_semua_training()
                if success:
                    st.success("✅ Semua model berhasil dilatih! Pilih model di dropdown atas untuk melihat laporan terbarunya.")
                    st.rerun()
                else:
                    st.error("Training gagal. Cek log terminal.")
            except Exception as e:
                st.error(f"Terjadi kesalahan saat training: {e}")



# ------------------------------------------------------------------------------
# TAB 2: STEGO ENCODER
# ------------------------------------------------------------------------------
with tab2:
    st.header("Penyisipan Watermark (Encoder)")

    # Banner indikator mode aktif
    if "Non-AI" in mode_encoder:
        st.markdown(
            f'<div class="mode-nonai">🔴 <b>Mode Non-AI Aktif</b> — Frame dipilih secara Sekuensial Naif '
            f'(tanpa Machine Learning).<br>Output disimpan ke sesi: <code>{active_session}</code></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="mode-ai">🟢 <b>Mode AI Aktif</b> — Frame dipilih menggunakan Gradient Boosting '
            f'(Machine Learning).<br>Output disimpan ke sesi: <code>{active_session}</code></div>',
            unsafe_allow_html=True
        )

    col_input1, col_input2 = st.columns(2)
    with col_input1:
        video_original = st.text_input("Path Video Asli (.mp4/.avi)", value=r"F:\TELKOM\Semester 8\TA FINAL\assets\Testing.mp4")
    with col_input2:
        logo_original = st.text_input("Path Logo Watermark (.png)", value=r"F:\TELKOM\Semester 8\TA FINAL\assets\Logooo.png")

    # --- Pilihan Model AI (hanya tampil saat mode AI) ---
    selected_ai_model = "Gradient Boosting"  # default
    if "Non-AI" not in mode_encoder:
        st.markdown("### 🧠 Pilihan Model AI")
        ai_model_options = list(MODEL_PATHS.keys())
        selected_ai_model = st.selectbox(
            "Pilih Algoritma Machine Learning untuk Seleksi Frame:",
            ai_model_options,
            key="ai_model_encoder",
            help="Model harus sudah dilatih terlebih dahulu (Tab 'Model AI & Data')."
        )
        # Tampilkan status ketersediaan model yang dipilih
        import pathlib
        model_pkl_path = MODEL_PATHS.get(selected_ai_model, "")
        if pathlib.Path(model_pkl_path).exists():
            st.success(f"✅ Model **{selected_ai_model}** sudah tersedia dan siap dipakai.")
        else:
            st.error(f"❌ Model **{selected_ai_model}** belum dilatih! Pergi ke Tab 'Model AI & Data' "
                     f"dan klik tombol 'Latih Ulang Semua Model'.")

    st.markdown("### Parameter Penyisipan")
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        alpha_val = st.slider("Alpha SS (Kekuatan Spread Spectrum)", min_value=5.0, max_value=50.0, value=float(ALPHA_SS), step=1.0)
    with col_p2:
        delta_val = st.slider("Delta QIM (Kekuatan Kuantisasi)", min_value=10.0, max_value=100.0, value=float(DELTA_QIM), step=5.0)
    with col_p3:
        secret_key_val = st.number_input("Secret Key (PN-Sequence Seed)", min_value=1, max_value=99999, value=int(SECRET_KEY), step=1)

    st.markdown("---")
    if st.button("🚀 Mulai Penyisipan (Encode)"):
        with st.spinner("Sedang memproses video... (Tunggu sebentar, CPU sedang bekerja penuh)"):
            try:
                # ================================================================
                # ROUTING: Arahkan ke encoder yang sesuai berdasarkan mode
                # ================================================================
                if "Non-AI" in mode_encoder:
                    success = stego_encoder_non_ai.run_encoder(
                        active_session, video_original, logo_original,
                        alpha_val, delta_val, secret_key_val
                    )
                else:
                    success = stego_encoder_ai.run_encoder(
                        active_session, video_original, logo_original,
                        alpha_val, delta_val, secret_key_val,
                        ai_model_name=selected_ai_model
                    )

                if success:
                    st.success(f"Video berhasil disisipi watermark! Disimpan di: {active_session_dir}/video_stego.avi")

                    # Hitung dan tampilkan PSNR & SSIM langsung setelah encoding
                    stego_path = os.path.join(active_session_dir, "video_stego.avi")
                    if os.path.exists(video_original) and os.path.exists(stego_path):
                        with st.spinner("Menghitung PSNR, SSIM, BER, & NC (Verifikasi Awal)..."):
                            psnr_val, ssim_val = benchmarking.benchmark_video_quality(video_original, stego_path)

                            # Jalankan Decoder untuk verifikasi ekstraksi awal (tanpa serangan)
                            result = stego_decoder.run_decoder(
                                active_session, "video_stego.avi",
                                secret_key_override=secret_key_val,
                                logo_original_path=logo_original
                            )
                            if isinstance(result, tuple):
                                _, ber_val, nc_val = result
                            else:
                                ber_val, nc_val = None, None

                        if psnr_val is not None:
                            st.markdown("### 📊 Kualitas Stego & Verifikasi Watermark (Tanpa Serangan)")
                            col_psnr, col_ssim, col_ber, col_nc = st.columns(4)
                            with col_psnr:
                                st.metric("PSNR", f"{psnr_val:.2f} dB", help=">40 dB = Sangat Baik")
                            with col_ssim:
                                st.metric("SSIM", f"{ssim_val:.4f}", help=">0.98 = Sangat Baik")
                            with col_ber:
                                st.metric("BER (Logo)", f"{ber_val:.4f}" if ber_val is not None else "N/A", help="Ideal 0.0000")
                            with col_nc:
                                st.metric("NC (Logo)", f"{nc_val:.4f}" if nc_val is not None else "N/A", help="Ideal 1.0000")

                            # Simpan ke file laporan
                            report_path = os.path.join(active_session_dir, "report_encoding.txt")
                            with open(report_path, "w", encoding="utf-8") as f:
                                f.write(f"=== LAPORAN ENCODING ({mode_encoder}) ===\n")
                                f.write(f"Video Asli : {video_original}\n")
                                f.write(f"Video Stego: {stego_path}\n")
                                f.write(f"PSNR       : {psnr_val:.2f} dB\n")
                                f.write(f"SSIM       : {ssim_val:.4f}\n")
                                f.write(f"BER        : {ber_val:.4f}\n" if ber_val is not None else "BER        : N/A\n")
                                f.write(f"NC         : {nc_val:.4f}\n" if nc_val is not None else "NC         : N/A\n")
                            st.info(f"Laporan metrik disimpan di: `{report_path}`")
                else:
                    st.error("Proses encoding gagal. Cek log terminal.")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

    # Tampilkan Video Stego Jika Ada
    video_stego_path = os.path.join(active_session_dir, "video_stego.avi")
    if os.path.exists(video_stego_path):
        st.markdown("---")
        st.subheader("Preview Video Stego")
        if "Non-AI" in mode_encoder:
            mode_label = "Non-AI (Sekuensial Naif)"
        else:
            mode_label = f"AI — {selected_ai_model}"
        st.info(f"Video AVI hasil encoding **{mode_label}** telah siap. (Gunakan pemutar video bawaan Windows untuk menonton).")
        st.text(f"Lokasi: {video_stego_path}")


# ------------------------------------------------------------------------------
# TAB 3: ATTACK SIMULATOR
# ------------------------------------------------------------------------------
with tab3:
    st.header("Simulasi Serangan (Attack Simulator)")
    st.markdown("Pilih jenis serangan yang ingin diterapkan pada **Video Stego**.")

    # Banner indikator sesi aktif
    if "Non-AI" in mode_encoder:
        st.markdown(
            f'<div class="mode-nonai">🔴 <b>Sesi Non-AI Aktif:</b> <code>{active_session}</code></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="mode-ai">🟢 <b>Sesi AI Aktif:</b> <code>{active_session}</code></div>',
            unsafe_allow_html=True
        )

    video_stego_path = os.path.join(active_session_dir, "video_stego.avi")
    if not os.path.exists(video_stego_path):
        st.warning("⚠️ Video stego belum tersedia untuk sesi ini. Lakukan proses Encoding terlebih dahulu!")
    else:
        st.success(f"Video Stego Ditemukan: {video_stego_path}")

        # Checkbox grid
        st.markdown("### Pilih Serangan")
        selected_attacks = []

        # Buat kolom agar checkbox rapi
        cols = st.columns(3)
        for idx, attack in enumerate(attack_sim.ATTACK_LIST):
            attack_name = attack[0]
            with cols[idx % 3]:
                if st.checkbox(attack_name, value=True):
                    selected_attacks.append(attack)

        if st.button("💣 Mulai Simulasi Serangan"):
            if len(selected_attacks) == 0:
                st.warning("Pilih minimal 1 jenis serangan!")
            else:
                with st.spinner(f"Sedang menjalankan {len(selected_attacks)} jenis serangan..."):
                    try:
                        success = attack_sim.run_attacks(active_session, selected_attacks)
                        if success:
                            st.success("Simulasi serangan berhasil! Silakan cek Tab Decoder & Benchmark.")
                        else:
                            st.error("Simulasi gagal.")
                    except Exception as e:
                        st.error(f"Terjadi kesalahan: {e}")

        st.markdown("---")
        st.subheader("🔥 Pengujian Batas Ekstrem (Chained Attack)")
        st.markdown("Mensimulasikan 5 serangan beruntun sekaligus pada 1 video (JPEG, Noise, Resize, Blur, Brightness).")

        if st.button("💣 Jalankan Serangan Bertubi-tubi (Chained)"):
            with st.spinner("Sedang menerapkan serangan beruntun..."):
                try:
                    success = chained_attack.run_chained_attack(active_session)
                    if success:
                        st.success("Serangan Ekstrem berhasil diterapkan! Output: attack_extreme_chained.avi")
                    else:
                        st.error("Serangan gagal.")
                except Exception as e:
                    st.error(f"Terjadi kesalahan: {e}")


# ------------------------------------------------------------------------------
# TAB 4: DECODER & BENCHMARK
# ------------------------------------------------------------------------------
with tab4:
    st.header("Ekstraksi & Benchmarking Kualitas")

    # Banner indikator sesi aktif
    if "Non-AI" in mode_encoder:
        st.markdown(
            f'<div class="mode-nonai">🔴 <b>Sesi Non-AI Aktif:</b> <code>{active_session}</code></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="mode-ai">🟢 <b>Sesi AI Aktif:</b> <code>{active_session}</code></div>',
            unsafe_allow_html=True
        )

    st.markdown("### ⚙️ Pengaturan File Asli (Referensi)")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        vid_orig = st.text_input("Video Asli (Untuk PSNR/SSIM)", value=r"F:\TELKOM\Semester 8\TA FINAL\assets\Testing.mp4", key="b_vid")
    with col_b2:
        log_orig = st.text_input("Logo Asli (Untuk BER/NC)", value=r"F:\TELKOM\Semester 8\TA FINAL\assets\Logooo.png", key="b_log")

    # Tampilkan Parameter Sesi Aktif
    key_file_path = os.path.join(active_session_dir, "stego_key.json")
    if os.path.exists(key_file_path):
        import json
        with open(key_file_path, "r") as f:
            key_data = json.load(f)

        st.markdown("### 📋 Parameter Penyisipan Terdeteksi (Kesesuaian Sesi)")
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Alpha SS (Input)", key_data["params"]["alpha_ss"])
        with col_m2:
            st.metric("Delta QIM (Input)", key_data["params"]["delta_qim"])
        with col_m3:
            st.metric("Secret Key (Input)", key_data["params"]["secret_key"])
        with col_m4:
            st.metric("Frame Terdaftar", len(key_data["embedded_frames"]))
        st.markdown("---")

    attacked_dir = os.path.join(active_session_dir, "attacked_videos")
    available_videos = ["video_stego.avi"]  # Default always available if encoded

    if os.path.exists(attacked_dir):
        available_videos.extend([
            os.path.join("attacked_videos", f) for f in os.listdir(attacked_dir)
            if f.endswith('.avi') or f.endswith('.mp4')
        ])

    st.markdown("### 1. Ekstraksi Watermark Individu")
    selected_video = st.selectbox("Pilih Video untuk Diekstrak Logonya:", available_videos)

    use_manual_key = st.checkbox("Gunakan Kunci Dekripsi Manual (Override untuk simulasi peretas)")
    key_override = None
    if use_manual_key:
        key_override = st.number_input("Masukkan Kunci Tebakan (Jika salah, logo akan hancur)", min_value=1, max_value=99999, value=999, step=1)

    if st.button("🔍 Ekstrak Logo dari Video Ini"):
        with st.spinner(f"Mengekstrak watermark dari {selected_video}..."):
            try:
                result = stego_decoder.run_decoder(
                    active_session, selected_video,
                    secret_key_override=key_override,
                    logo_original_path=log_orig
                )
                if isinstance(result, tuple):
                    success, ber_val, nc_val = result
                else:
                    success, ber_val, nc_val = result, None, None

                if success:
                    st.success("Logo berhasil diekstrak!")

                    # Hitung PSNR & SSIM untuk video individu ini
                    with st.spinner("Menghitung PSNR & SSIM..."):
                        selected_video_path = os.path.join(active_session_dir, selected_video)
                        psnr_val, ssim_val = benchmarking.benchmark_video_quality(vid_orig, selected_video_path)

                    if psnr_val is not None or ber_val is not None:
                        st.markdown("#### 📊 Evaluasi Kualitas & Ketahanan")
                        col_psnr, col_ssim, col_ber, col_nc = st.columns(4)
                        with col_psnr:
                            st.metric("PSNR (Video)", f"{psnr_val:.2f} dB" if psnr_val is not None else "N/A")
                        with col_ssim:
                            st.metric("SSIM (Video)", f"{ssim_val:.4f}" if ssim_val is not None else "N/A")
                        with col_ber:
                            st.metric("BER (Watermark)", f"{ber_val:.4f}" if ber_val is not None else "N/A", help="Lebih kecil lebih baik (0.0 = Sempurna)")
                        with col_nc:
                            st.metric("NC (Watermark)", f"{nc_val:.4f}" if nc_val is not None else "N/A", help="Lebih mendekati 1.0 lebih baik (1.0 = Sempurna)")

                        # Simpan ke file laporan
                        report_path = os.path.join(active_session_dir, f"report_decoding_{os.path.basename(selected_video)}.txt")
                        with open(report_path, "w", encoding="utf-8") as f:
                            f.write(f"=== LAPORAN DECODING: {selected_video} ===\n")
                            f.write(f"Video Asli : {vid_orig}\n")
                            f.write(f"Video Stego: {selected_video_path}\n")
                            f.write(f"PSNR       : {psnr_val:.2f} dB\n" if psnr_val is not None else "PSNR       : N/A\n")
                            f.write(f"SSIM       : {ssim_val:.4f}\n" if ssim_val is not None else "SSIM       : N/A\n")
                            f.write(f"BER        : {ber_val:.4f}\n" if ber_val is not None else "BER        : N/A\n")
                            f.write(f"NC         : {nc_val:.4f}\n" if nc_val is not None else "NC         : N/A\n")
                        st.info(f"Laporan metrik disimpan di: `{report_path}`")

                else:
                    st.error("Gagal mengekstrak logo.")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

    # Menampilkan hasil ekstraksi jika ada
    logo_filename = "extracted_logo_" + os.path.basename(selected_video).replace(".avi", "").replace(".mp4", "") + "_comparison.png"
    comparison_path = os.path.join(active_session_dir, logo_filename)
    if os.path.exists(comparison_path):
        st.image(comparison_path, caption=f"Hasil Ekstraksi: {selected_video}", width=600)

    st.markdown("---")
    st.markdown("### 2. Full Benchmarking (Semua Metrik)")
    st.info("Tombol ini akan mengevaluasi SEMUA video secara otomatis dan mencetak laporannya.")

    if st.button("📈 Jalankan Benchmarking Lengkap"):
        with st.spinner("Sedang memproses benchmark untuk semua video. Ini mungkin memakan waktu..."):
            try:
                success = benchmarking.run_benchmarking(active_session, vid_orig, log_orig)
                if success:
                    st.success("Benchmarking selesai!")
                else:
                    st.error("Gagal menjalankan benchmarking.")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

    # Tampilkan Kartu PSNR & SSIM jika benchmark_summary.txt tersedia
    summary_txt = os.path.join(active_session_dir, "benchmark_report", "benchmark_summary.txt")
    if os.path.exists(summary_txt):
        with open(summary_txt, "r", encoding="utf-8") as f:
            summary_content = f.read()
        # Parse PSNR dan SSIM dari summary text
        psnr_display = "-"
        ssim_display = "-"
        for line in summary_content.split("\n"):
            if "PSNR" in line and "dB" in line:
                try:
                    psnr_display = line.split(":")[1].strip().replace("dB", "").strip()
                except: pass
            if "SSIM" in line and "0." in line:
                try:
                    ssim_display = line.split(":")[1].strip()
                except: pass

        st.markdown("#### 📊 Kualitas Video (Transparansi)")
        col_q1, col_q2, col_q3 = st.columns(3)
        with col_q1:
            st.metric("PSNR (Original vs Stego)", f"{psnr_display} dB", help=">40 dB = Sangat Baik, >35 dB = Cukup")
        with col_q2:
            st.metric("SSIM (Original vs Stego)", ssim_display, help=">0.98 = Sangat Baik, >0.95 = Cukup")
        with col_q3:
            try:
                psnr_num = float(psnr_display)
                if psnr_num > 40:
                    st.metric("Status Transparansi", "✅ Sangat Baik")
                elif psnr_num > 35:
                    st.metric("Status Transparansi", "⚠️ Cukup")
                else:
                    st.metric("Status Transparansi", "❌ Buruk")
            except:
                st.metric("Status Transparansi", "—")
        st.markdown("---")

    # Tampilkan Tabel Hasil Benchmark Jika Ada
    csv_path = os.path.join(active_session_dir, "benchmark_report", "benchmark_results.csv")
    if os.path.exists(csv_path):
        st.markdown("#### Tabel Hasil Ketahanan (Robustness)")
        df = pd.read_csv(csv_path)

        # Color formatting
        def highlight_ber(val):
            if not isinstance(val, (int, float)): return ''
            color = 'lightgreen' if val < 0.01 else ('orange' if val < 0.1 else 'lightcoral')
            return f'background-color: {color}'

        def highlight_nc(val):
            if not isinstance(val, (int, float)): return ''
            color = 'lightgreen' if val > 0.99 else ('orange' if val > 0.90 else 'lightcoral')
            return f'background-color: {color}'

        styled_df = df.style.map(highlight_ber, subset=['BER']).map(highlight_nc, subset=['NC'])
        st.dataframe(styled_df, use_container_width=True)

    # Tampilkan Grafik Hasil Jika Ada
    report_dir = os.path.join(active_session_dir, "benchmark_report")
    if os.path.exists(report_dir):
        st.markdown("#### Grafik Laporan Visual")
        c1, c2 = st.columns(2)
        with c1:
            if os.path.exists(os.path.join(report_dir, "ber_chart.png")):
                st.image(os.path.join(report_dir, "ber_chart.png"))
        with c2:
            if os.path.exists(os.path.join(report_dir, "nc_chart.png")):
                st.image(os.path.join(report_dir, "nc_chart.png"))
        if os.path.exists(os.path.join(report_dir, "ranking_chart.png")):
            st.image(os.path.join(report_dir, "ranking_chart.png"), use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 5: PERBANDINGAN AI vs NON-AI (BARU)
# ------------------------------------------------------------------------------
with tab5:
    st.header("📈 Perbandingan Metode: AI vs Non-AI")
    st.markdown("""
    Tab ini menampilkan **perbandingan langsung** antara dua metode penyisipan:
    - 🟢 **AI (Gradient Boosting)**: Frame dipilih adaptif berdasarkan prediksi Machine Learning.
    - 🔴 **Non-AI (Sekuensial Naif)**: Frame dipilih langsung secara berurutan tanpa analisis kualitas.

    > **Cara Menggunakan Tab Ini:**
    > 1. Jalankan **Encoder → Attack → Benchmark** dengan mode **AI** (sesi: `Nama_Sesi`).
    > 2. Ganti mode ke **Non-AI** di sidebar → Ulangi proses yang sama (sesi: `Nama_Sesi_Non_AI`).
    > 3. Kembali ke tab ini dan masukkan nama sesi dasar di bawah.
    """)

    st.markdown("---")

    # Input nama sesi dasar
    col_ref1, col_ref2 = st.columns(2)
    with col_ref1:
        compare_session_base = st.text_input(
            "Nama Sesi Dasar (tanpa akhiran _Non_AI):",
            value=session_name,
            key="compare_session",
            help="Contoh: 'Testing_Web_1'. Sistem otomatis mencari 'Testing_Web_1' (AI) dan 'Testing_Web_1_Non_AI' (Non-AI)."
        )
    with col_ref2:
        vid_orig_compare = st.text_input(
            "Path Video Asli (Referensi):",
            value=r"F:\TELKOM\Semester 8\TA FINAL\assets\Testing.mp4",
            key="vid_orig_compare"
        )

    # Tentukan path CSV benchmarking dari kedua sesi
    session_ai_dir    = os.path.join(OUTPUT_DIR, compare_session_base)
    session_nonai_dir = os.path.join(OUTPUT_DIR, compare_session_base + "_Non_AI")
    csv_ai_path       = os.path.join(session_ai_dir, "benchmark_report", "benchmark_results.csv")
    csv_nonai_path    = os.path.join(session_nonai_dir, "benchmark_report", "benchmark_results.csv")

    ai_exists    = os.path.exists(csv_ai_path)
    nonai_exists = os.path.exists(csv_nonai_path)

    # Status ketersediaan data
    st.markdown("### Status Data Benchmarking")
    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        if ai_exists:
            st.success(f"✅ Data AI ditemukan → Sesi: `{compare_session_base}`")
        else:
            st.error(f"❌ Data AI belum ada → Sesi: `{compare_session_base}`\n\nJalankan Full Benchmarking (mode AI) terlebih dahulu.")
    with col_stat2:
        if nonai_exists:
            st.success(f"✅ Data Non-AI ditemukan → Sesi: `{compare_session_base}_Non_AI`")
        else:
            st.error(f"❌ Data Non-AI belum ada → Sesi: `{compare_session_base}_Non_AI`\n\nJalankan Full Benchmarking (mode Non-AI) terlebih dahulu.")

    # Tampilkan perbandingan hanya jika kedua data tersedia
    if ai_exists and nonai_exists:
        st.markdown("---")
        st.markdown("### 📊 Tabel Perbandingan Hasil Benchmark")

        df_ai    = pd.read_csv(csv_ai_path)
        df_nonai = pd.read_csv(csv_nonai_path)

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("**🟢 Metrik AI — Gradient Boosting**")
            st.dataframe(df_ai, use_container_width=True)
        with col_t2:
            st.markdown("**🔴 Metrik Non-AI — Sekuensial Naif**")
            st.dataframe(df_nonai, use_container_width=True)

        st.markdown("---")
        st.markdown("### 🏆 Ringkasan Rata-Rata Metrik")

        # Hitung rata-rata untuk setiap metrik yang ada di kedua DataFrame
        metrics_compare = {}
        for col_name in ["BER", "NC", "PSNR", "SSIM"]:
            if col_name in df_ai.columns and col_name in df_nonai.columns:
                avg_ai    = pd.to_numeric(df_ai[col_name], errors='coerce').mean()
                avg_nonai = pd.to_numeric(df_nonai[col_name], errors='coerce').mean()
                metrics_compare[col_name] = {"AI": avg_ai, "Non-AI": avg_nonai}

        if metrics_compare:
            cols_metric = st.columns(len(metrics_compare))
            for i, (metric_name, values) in enumerate(metrics_compare.items()):
                with cols_metric[i]:
                    ai_val    = values["AI"]
                    nonai_val = values["Non-AI"]
                    delta     = ai_val - nonai_val

                    # Tentukan pemenang berdasarkan jenis metrik
                    if metric_name == "BER":
                        # BER: lebih kecil = lebih baik
                        winner = "🟢 AI Lebih Baik" if delta < 0 else ("🔴 Non-AI Lebih Baik" if delta > 0 else "🟰 Sama")
                    else:
                        # NC, PSNR, SSIM: lebih besar = lebih baik
                        winner = "🟢 AI Lebih Baik" if delta > 0 else ("🔴 Non-AI Lebih Baik" if delta < 0 else "🟰 Sama")

                    st.markdown(f"**{metric_name}**")
                    st.metric("🟢 AI (Rata-rata)", f"{ai_val:.4f}")
                    st.metric("🔴 Non-AI (Rata-rata)", f"{nonai_val:.4f}", delta=f"{delta:+.4f}")
                    st.caption(winner)

        st.markdown("---")
        st.markdown("### 🖼️ Perbandingan Visual Logo Hasil Ekstraksi")
        st.info("Perbandingan gambar logo yang berhasil diekstrak dari video stego masing-masing metode.")

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("**🟢 Logo Hasil Ekstraksi — Mode AI**")
            ai_logo_path = os.path.join(session_ai_dir, "extracted_logo_video_stego_comparison.png")
            if os.path.exists(ai_logo_path):
                st.image(ai_logo_path, use_container_width=True)
            else:
                st.warning("Gambar perbandingan logo AI belum tersedia.\nJalankan Decoder pada sesi AI terlebih dahulu.")

        with col_img2:
            st.markdown("**🔴 Logo Hasil Ekstraksi — Mode Non-AI**")
            nonai_logo_path = os.path.join(session_nonai_dir, "extracted_logo_video_stego_comparison.png")
            if os.path.exists(nonai_logo_path):
                st.image(nonai_logo_path, use_container_width=True)
            else:
                st.warning("Gambar perbandingan logo Non-AI belum tersedia.\nJalankan Decoder pada sesi Non-AI terlebih dahulu.")

    else:
        st.markdown("---")
        st.info(
            "💡 **Panduan Lengkap untuk Mengisi Tab Ini:**\n\n"
            "**Langkah 1 (Mode AI):**\n"
            "- Di sidebar, pilih: `🟢 AI — Gradient Boosting`\n"
            "- Jalankan Tab 2 (Encode) → Tab 3 (Attack) → Tab 4 (Benchmark Lengkap)\n\n"
            "**Langkah 2 (Mode Non-AI):**\n"
            "- Di sidebar, ganti ke: `🔴 Non-AI — Sekuensial (Naif)`\n"
            "- Ulangi: Tab 2 (Encode) → Tab 3 (Attack) → Tab 4 (Benchmark Lengkap)\n\n"
            "**Langkah 3:**\n"
            "- Kembali ke tab ini untuk melihat perbandingan otomatis!"
        )
