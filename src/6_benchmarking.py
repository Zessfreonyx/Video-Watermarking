import cv2
import numpy as np
import os
import json
import warnings
import importlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim

from config import OUTPUT_DIR, BLOCK_SIZE, ALPHA_SS, DELTA_QIM, SECRET_KEY, WATERMARK_SIZE

# Import fungsi dekoder dari 5_stego_decoder (menghindari duplikasi kode)
_decoder_module = importlib.import_module("5_stego_decoder")
extract_bits_from_frame = _decoder_module.extract_bits_from_frame

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI BENCHMARKING
# ==============================================================================
# *** GANTI SESSION_NAME sesuai sesi yang ingin di-benchmark ***
SESSION_NAME  = "Testing_Web_4"

SESSION_DIR   = os.path.join(OUTPUT_DIR, SESSION_NAME)
ATTACK_DIR    = os.path.join(SESSION_DIR, "attacked_videos")
REPORT_DIR    = os.path.join(SESSION_DIR, "benchmark_report")

VIDEO_ORIGINAL = r"F:\TELKOM\Semester 8\TA FINAL\assets\Testing.mp4"
VIDEO_STEGO    = os.path.join(SESSION_DIR, "video_stego.avi")
KEY_FILE       = os.path.join(SESSION_DIR, "stego_key.json")
LOGO_ORIGINAL  = r"F:\TELKOM\Semester 8\TA FINAL\assets\Logooo.png"


# ==============================================================================
# BAGIAN 1: FUNGSI KUALITAS VIDEO (PSNR & SSIM)
# ==============================================================================
def calculate_psnr(frame1, frame2):
    """PSNR antara dua frame. Semakin tinggi = semakin mirip (transparan)."""
    mse = np.mean((frame1.astype(np.float64) - frame2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(255.0 ** 2 / mse)


def calculate_ssim(frame1, frame2):
    """SSIM antara dua frame. Semakin dekat 1.0 = semakin mirip."""
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    score, _ = ssim(gray1, gray2, full=True)
    return score


def benchmark_video_quality(original_path, stego_path, sample_frames=30):
    """
    Hitung PSNR dan SSIM rata-rata dari N frame sample
    antara video original dan video stego.
    """
    cap_orig  = cv2.VideoCapture(original_path)
    cap_stego = cv2.VideoCapture(stego_path)

    if not cap_orig.isOpened() or not cap_stego.isOpened():
        return None, None

    total = min(int(cap_orig.get(cv2.CAP_PROP_FRAME_COUNT)),
                int(cap_stego.get(cv2.CAP_PROP_FRAME_COUNT)))

    step      = max(1, total // sample_frames)
    mse_list  = []
    ssim_list = []

    for i in range(0, total, step):
        cap_orig.set(cv2.CAP_PROP_POS_FRAMES, i)
        cap_stego.set(cv2.CAP_PROP_POS_FRAMES, i)

        ret1, f1 = cap_orig.read()
        ret2, f2 = cap_stego.read()

        if not ret1 or not ret2:
            break
        if f1.shape != f2.shape:
            f2 = cv2.resize(f2, (f1.shape[1], f1.shape[0]))

        # Hitung MSE (Mean Squared Error) per frame
        mse = np.mean((f1.astype(np.float64) - f2.astype(np.float64)) ** 2)
        mse_list.append(mse)
        
        # SSIM
        ssim_list.append(calculate_ssim(f1, f2))

    cap_orig.release()
    cap_stego.release()

    if not mse_list:
        return None, None
        
    # Hitung rata-rata global MSE dari semua frame sampel
    avg_mse = np.mean(mse_list)
    
    # Konversi rata-rata MSE menjadi PSNR (mencegah bug 'inf' jika ada frame yg tidak dimodifikasi)
    if avg_mse == 0:
        avg_psnr = float('inf')
    else:
        avg_psnr = 10 * np.log10(255.0 ** 2 / avg_mse)
        
    return avg_psnr, np.mean(ssim_list)


# ==============================================================================
# BAGIAN 2: FUNGSI DEKODER (BER & NC)
# Fungsi extract_bits_from_frame() di-import dari 5_stego_decoder.py
# agar tidak ada duplikasi kode (single source of truth).
# ==============================================================================


def benchmark_robustness(video_path, embedded_frames, total_bits, orig_bits, orig_logo, secret_key, delta_qim):
    """
    Hitung BER dan NC dari satu video (stego atau attacked).
    Gunakan majority voting dari semua embedded frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None

    total_video_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    valid_frames  = set(f for f in embedded_frames if f < total_video_f)

    all_extracted = []
    for fidx in range(total_video_f):
        ret, frame = cap.read()
        if not ret:
            break
        if fidx in valid_frames:
            bits = extract_bits_from_frame(frame, total_bits, secret_key, delta_qim)
            all_extracted.append(bits)

    cap.release()

    if not all_extracted:
        return 1.0, 0.0

    # Majority Voting
    vote_sum   = np.sum(np.array(all_extracted), axis=0)
    final_bits = np.where(vote_sum >= 0, 1, -1)

    # Rekonstruksi logo
    pixels = np.where(final_bits == 1, 255, 0).astype(np.uint8)
    ext_logo = pixels.reshape(orig_logo.shape[1], orig_logo.shape[0])

    # Hitung BER
    ber = np.sum(orig_bits != final_bits) / len(orig_bits)

    # Hitung NC
    o   = orig_logo.astype(np.float64).flatten()
    e   = ext_logo.astype(np.float64).flatten()
    den = np.sqrt(np.sum(o**2) * np.sum(e**2))
    nc  = np.sum(o*e) / den if den > 0 else 0.0

    return ber, nc


# ==============================================================================
# BAGIAN 3: GENERATE LAPORAN VISUAL
# ==============================================================================
def generate_report(df, psnr_stego, ssim_stego, session_name):
    """Buat grafik dan tabel laporan benchmarking lengkap."""
    os.makedirs(REPORT_DIR, exist_ok=True)

    attack_names = df["Attack"].tolist()
    ber_values   = df["BER"].tolist()
    nc_values    = df["NC"].tolist()
    x            = range(len(attack_names))

    # ---- Plot 1: BER per Serangan ----
    fig, ax = plt.subplots(figsize=(14, 5))
    colors  = ["green" if b < 0.01 else ("orange" if b < 0.1 else "red") for b in ber_values]
    bars    = ax.bar(x, ber_values, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(y=0.01, color="green",  linestyle="--", alpha=0.7, label="BER=0.01 (Sangat Baik)")
    ax.axhline(y=0.10, color="orange", linestyle="--", alpha=0.7, label="BER=0.10 (Batas Cukup)")
    ax.set_xticks(x)
    ax.set_xticklabels(attack_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("BER (Bit Error Rate)")
    ax.set_title(f"BER per Jenis Serangan — Session: {session_name}", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, max(max(ber_values) * 1.2, 0.15))
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "ber_chart.png"), dpi=150)
    plt.close()

    # ---- Plot 2: NC per Serangan ----
    fig, ax = plt.subplots(figsize=(14, 5))
    colors  = ["green" if n > 0.99 else ("orange" if n > 0.90 else "red") for n in nc_values]
    ax.bar(x, nc_values, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(y=0.99, color="green",  linestyle="--", alpha=0.7, label="NC=0.99 (Sangat Baik)")
    ax.axhline(y=0.90, color="orange", linestyle="--", alpha=0.7, label="NC=0.90 (Batas Cukup)")
    ax.set_xticks(x)
    ax.set_xticklabels(attack_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("NC (Normalized Correlation)")
    ax.set_title(f"NC per Jenis Serangan — Session: {session_name}", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "nc_chart.png"), dpi=150)
    plt.close()

    # ---- Plot 3: Radar Chart (BER + NC Gabungan) ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    df_sorted_ber = df.sort_values("BER")
    df_sorted_nc  = df.sort_values("NC", ascending=False)

    axes[0].barh(df_sorted_ber["Attack"], df_sorted_ber["BER"],
                 color=["green" if b < 0.01 else "orange" if b < 0.1 else "red"
                        for b in df_sorted_ber["BER"]])
    axes[0].set_title("BER (Terkecil = Terbaik)", fontweight="bold")
    axes[0].set_xlabel("BER")

    axes[1].barh(df_sorted_nc["Attack"], df_sorted_nc["NC"],
                 color=["green" if n > 0.99 else "orange" if n > 0.90 else "red"
                        for n in df_sorted_nc["NC"]])
    axes[1].set_title("NC (Terbesar = Terbaik)", fontweight="bold")
    axes[1].set_xlabel("NC")

    plt.suptitle(f"Ranking Ketahanan Serangan — {session_name}", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "ranking_chart.png"), dpi=150)
    plt.close()

    # ---- Simpan CSV Hasil ----
    csv_path = os.path.join(REPORT_DIR, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)

    # ---- Simpan Ringkasan Teks ----
    txt_path = os.path.join(REPORT_DIR, "benchmark_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"=== BENCHMARK REPORT — {session_name} ===\n\n")
        f.write(f"KUALITAS VIDEO (Transparansi):\n")
        f.write(f"  PSNR (Original vs Stego) : {psnr_stego:.2f} dB\n")
        f.write(f"  SSIM (Original vs Stego) : {ssim_stego:.4f}\n\n")
        f.write(f"KETAHANAN WATERMARK (per Serangan):\n")
        f.write(f"{'No.':<5}{'Serangan':<35}{'BER':<10}{'NC':<10}{'Status'}\n")
        f.write("-" * 70 + "\n")
        for i, row in df.iterrows():
            status = "SANGAT BAIK" if row["BER"] < 0.01 else ("CUKUP" if row["BER"] < 0.1 else "BURUK")
            f.write(f"{i+1:<5}{row['Attack']:<35}{row['BER']:<10.4f}{row['NC']:<10.4f}{status}\n")
        f.write("\n")
        f.write(f"BER Rata-rata : {df['BER'].mean():.4f}\n")
        f.write(f"NC  Rata-rata : {df['NC'].mean():.4f}\n")

    print(f"    -> BER Chart     : {os.path.join(REPORT_DIR, 'ber_chart.png')}")
    print(f"    -> NC Chart      : {os.path.join(REPORT_DIR, 'nc_chart.png')}")
    print(f"    -> Ranking Chart : {os.path.join(REPORT_DIR, 'ranking_chart.png')}")
    print(f"    -> CSV Hasil     : {csv_path}")
    print(f"    -> Summary TXT   : {txt_path}")


# ==============================================================================
# MAIN PROGRAM
# ==============================================================================
def run_benchmarking(session_name, video_original, logo_original):
    mode_label = "NON-AI SEQUENTIAL" if "Non_AI" in session_name else "AI HYBRID"
    print("\n" + "=" * 65)
    print(f"   BENCHMARKING - {mode_label} VIDEO STEGANOGRAPHY")
    print(f"   Session: {session_name}")
    print("=" * 65)

    # Setup paths dynamically
    session_dir = os.path.join(OUTPUT_DIR, session_name)
    video_stego = os.path.join(session_dir, "video_stego.avi")
    key_file    = os.path.join(session_dir, "stego_key.json")
    attack_dir  = os.path.join(session_dir, "attacked_videos")

    # Validasi file-file yang dibutuhkan
    for path, label in [(video_stego, "Video Stego"), (key_file, "Key File"),
                        (logo_original, "Logo Original"), (video_original, "Video Original")]:
        if not os.path.exists(path):
            print(f"[ERROR] {label} tidak ditemukan: {path}")
            return False

    # 1. Load Key File
    print(f"\n[1] Membaca Key File...")
    with open(key_file, "r") as f:
        key_data = json.load(f)
    embedded_frames = key_data["embedded_frames"]
    total_bits      = key_data["metadata"]["total_bits"]
    wm_size         = tuple(key_data["metadata"]["watermark_size"])
    secret_key      = key_data["params"]["secret_key"]
    delta_qim       = key_data["params"]["delta_qim"]
    print(f"    -> Frame disisipi : {len(embedded_frames)} frame")
    print(f"    -> Total bit      : {total_bits} bit")

    # 2. Load Logo Asli
    print(f"\n[2] Memuat Logo Original...")
    logo_img = cv2.imread(logo_original, cv2.IMREAD_GRAYSCALE)
    logo_img = cv2.resize(logo_img, wm_size, interpolation=cv2.INTER_AREA)
    _, logo_bin = cv2.threshold(logo_img, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    orig_bits   = np.where(logo_bin.flatten() > 127, 1, -1)
    print(f"    -> Ukuran Logo : {wm_size[0]}x{wm_size[1]} = {total_bits} bit")

    # 3. Hitung Kualitas Video (PSNR & SSIM)
    print(f"\n[3] Menghitung Kualitas Video (PSNR & SSIM)...")
    psnr_stego, ssim_stego = benchmark_video_quality(video_original, video_stego)
    if psnr_stego:
        psnr_label = "✅ BAIK" if psnr_stego > 40 else ("⚠️ CUKUP" if psnr_stego > 35 else "❌ BURUK")
        ssim_label = "✅ BAIK" if ssim_stego > 0.98 else ("⚠️ CUKUP" if ssim_stego > 0.95 else "❌ BURUK")
        print(f"    -> PSNR  : {psnr_stego:.2f} dB  {psnr_label}")
        print(f"    -> SSIM  : {ssim_stego:.4f}    {ssim_label}")
    else:
        psnr_stego, ssim_stego = 0, 0
        print(f"    -> [WARNING] Tidak bisa menghitung PSNR/SSIM")

    # 4. Benchmark Robustness dari semua attacked video
    print(f"\n[4] Benchmark Ketahanan Watermark dari semua serangan...")

    # Kumpulkan semua video untuk diuji (stego asli + semua attacked)
    attack_videos = []
    attack_videos.append(("No Attack (Stego Asli)", video_stego))

    if os.path.exists(attack_dir):
        for fname in sorted(os.listdir(attack_dir)):
            if fname.endswith(".avi") or fname.endswith(".mp4"):
                attack_name = fname.replace(".avi","").replace(".mp4","").replace("attack_","").replace("_"," ").title()
                attack_videos.append((attack_name, os.path.join(attack_dir, fname)))
    else:
        print(f"    [WARNING] Folder attacked_videos tidak ditemukan.")
        print(f"              Jalankan dulu 4_attack_sim.py!")

    results = []
    for attack_name, vid_path in tqdm(attack_videos, desc="Benchmarking", unit="attack"):
        ber, nc = benchmark_robustness(vid_path, embedded_frames, total_bits, orig_bits, logo_bin, secret_key, delta_qim)
        if ber is not None:
            results.append({"Attack": attack_name, "BER": round(ber, 4), "NC": round(nc, 4)})

    if not results:
        print("[ERROR] Tidak ada hasil yang bisa dievaluasi!")
        return False

    # 5. Tampilkan Tabel Hasil
    df = pd.DataFrame(results)
    print(f"\n{'='*65}")
    print(f"   HASIL BENCHMARKING — {session_name}")
    print(f"{'='*65}")
    print(f"  PSNR (Transparansi) : {psnr_stego:.2f} dB")
    print(f"  SSIM (Transparansi) : {ssim_stego:.4f}")
    print(f"\n  {'Serangan':<35} {'BER':>8} {'NC':>8}  Status")
    print(f"  {'-'*60}")
    for _, row in df.iterrows():
        status = "✅ BAIK" if row["BER"] < 0.01 else ("⚠️ CUKUP" if row["BER"] < 0.1 else "❌ BURUK")
        print(f"  {row['Attack']:<35} {row['BER']:>8.4f} {row['NC']:>8.4f}  {status}")
    print(f"\n  BER Rata-rata: {df['BER'].mean():.4f}")
    print(f"  NC  Rata-rata: {df['NC'].mean():.4f}")
    print(f"{'='*65}")

    # 6. Generate Laporan Visual
    global REPORT_DIR
    REPORT_DIR = os.path.join(session_dir, "benchmark_report")
    print(f"\n[5] Menyimpan Laporan Visual...")
    generate_report(df, psnr_stego, ssim_stego, session_name)

    print(f"\n{'='*65}")
    print(f"[SELESAI] Benchmarking selesai!")
    print(f"  -> Laporan tersimpan di: {REPORT_DIR}")
    print(f"{'='*65}")
    return True

if __name__ == "__main__":
    run_benchmarking(SESSION_NAME, VIDEO_ORIGINAL, LOGO_ORIGINAL)
