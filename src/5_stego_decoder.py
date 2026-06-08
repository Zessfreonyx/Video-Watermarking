import cv2
import numpy as np
import os
import json
import warnings
from tqdm import tqdm

from config import (
    OUTPUT_DIR, BLOCK_SIZE, ALPHA_SS, DELTA_QIM,
    SECRET_KEY, WATERMARK_SIZE
)

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI DECODER
# ==============================================================================
# *** GANTI SESSION_NAME sesuai sesi yang ingin didecode ***
SESSION_NAME  = "Testing_Web_4"   # Harus sama dengan yang dipakai di Encoder!

SESSION_DIR   = os.path.join(OUTPUT_DIR, SESSION_NAME)

# Default: video stego asli. Ganti ke attacked video untuk uji ketahanan:
# Contoh: os.path.join(SESSION_DIR, "attacked_videos", "attack_jpeg_q50.avi")
VIDEO_INPUT   = os.path.join(SESSION_DIR, "attacked_videos", "attack_dark.avi")
KEY_FILE      = os.path.join(SESSION_DIR, "stego_key.json")
LOGO_ORIGINAL = r"F:\TELKOM\Semester 8\TA FINAL\assets\Logooo.png"
OUTPUT_LOGO   = os.path.join(SESSION_DIR, "dark_extracted_logo.png")


# ==============================================================================
# BAGIAN 1: LOAD KEY FILE
# ==============================================================================
def load_key_file(key_path):
    """
    Membaca file JSON yang dihasilkan oleh Encoder.
    Berisi informasi frame mana yang disisipi watermark.
    """
    if not os.path.exists(key_path):
        print(f"[ERROR] Key file tidak ditemukan: {key_path}")
        print(f"        Key file dihasilkan oleh 3_stego_encoder.py")
        exit()

    with open(key_path, "r") as f:
        key_data = json.load(f)

    embedded_frames = key_data["embedded_frames"]
    wm_size         = tuple(key_data["metadata"]["watermark_size"])
    total_bits      = key_data["metadata"]["total_bits"]
    secret_key      = key_data["params"]["secret_key"]
    delta_qim       = key_data["params"]["delta_qim"]

    print(f"    -> Frame yang disisipi : {len(embedded_frames)} frame")
    print(f"    -> Ukuran Watermark    : {wm_size[0]}x{wm_size[1]} = {total_bits} bit")
    print(f"    -> Secret Key         : {secret_key}")
    print(f"    -> Delta QIM Dipakai  : {delta_qim}")

    return embedded_frames, wm_size, total_bits, secret_key, delta_qim


# ==============================================================================
# BAGIAN 2: EKSTRAKSI BIT DARI SATU FRAME (Hybrid SS + QIM Decoder)
# ==============================================================================
def extract_bits_from_frame(frame, num_bits, secret_key, delta_qim):
    """
    Mengekstrak bit-bit watermark dari satu frame menggunakan
    metode inverse Hybrid (SS + QIM).
    Return: array berisi bit-bit yang diekstrak (nilai 1 atau -1)
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w    = gray.shape

    np.random.seed(secret_key)
    pn_seq  = np.random.randn(BLOCK_SIZE, BLOCK_SIZE)
    pn_seq[0, 0] = 0  # Ignore DC coefficient

    extracted_bits = []

    for y in range(0, h - BLOCK_SIZE + 1, BLOCK_SIZE):
        for x in range(0, w - BLOCK_SIZE + 1, BLOCK_SIZE):
            if len(extracted_bits) >= num_bits:
                break

            block   = gray[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE].astype(np.float32)
            dct     = cv2.dct(block)

            # --- Dekode SS: Korelasi dengan PN Sequence ---
            ss_score = np.sum(dct * pn_seq)
            bit_ss   = 1 if ss_score > 0 else -1

            # --- Dekode QIM: Cek Paritas Koefisien AC ---
            qim_votes = []
            for r, c in [(1, 1), (0, 2), (2, 0)]:
                q_idx = int(np.round(dct[r, c] / delta_qim))
                qim_votes.append(1 if q_idx % 2 == 0 else -1)
            bit_qim = 1 if sum(qim_votes) >= 0 else -1

            # --- Majority Voting SS vs QIM ---
            # --- Hybrid Logic: Gabungan SS dan QIM ---
            qim_sum = sum(qim_votes)
            if abs(qim_sum) == 3:
                # Jika 3 koefisien QIM sepakat (sangat yakin), percayai QIM
                final_bit = 1 if qim_sum > 0 else -1
            else:
                # Jika QIM ragu-ragu (ada koefisien yang rusak kena kompresi), percayai SS
                final_bit = bit_ss

            extracted_bits.append(final_bit)

        if len(extracted_bits) >= num_bits:
            break

    # Pad jika kurang (frame terlalu kecil)
    while len(extracted_bits) < num_bits:
        extracted_bits.append(-1)

    return np.array(extracted_bits[:num_bits])


# ==============================================================================
# BAGIAN 3: REKONSTRUKSI LOGO (Majority Voting dari Semua Frame)
# ==============================================================================
def reconstruct_logo_majority_vote(all_extracted_bits):
    """
    Menggunakan Majority Voting dari semua frame yang diekstrak
    untuk menentukan nilai bit yang paling sering muncul.

    Contoh: Frame 1 hasilkan bit ke-5 = 1
            Frame 2 hasilkan bit ke-5 = 1
            Frame 3 hasilkan bit ke-5 = -1
            → Majority = 1 (2 vs 1)

    Semakin banyak frame → semakin akurat hasilnya.
    """
    all_bits  = np.array(all_extracted_bits)  # Shape: (n_frames, n_bits)
    vote_sum  = np.sum(all_bits, axis=0)       # Jumlahkan suara tiap bit
    final_bits = np.where(vote_sum >= 0, 1, -1) # Positif = 1, Negatif = -1
    return final_bits


def bits_to_logo(bits, size):
    """
    Mengubah array bit (1 atau -1) kembali menjadi gambar logo biner.
    """
    # Konversi bit ke nilai piksel (1 → 255 putih, -1 → 0 hitam)
    pixels = np.where(np.array(bits) == 1, 255, 0).astype(np.uint8)
    logo   = pixels.reshape(size[1], size[0])  # Reshape ke ukuran gambar
    return logo


# ==============================================================================
# BAGIAN 4: EVALUASI KUALITAS EKSTRAKSI
# ==============================================================================
def calculate_ber(original_bits, extracted_bits):
    """
    BER (Bit Error Rate): Persentase bit yang salah diekstrak.
    BER = 0.0  → Sempurna (identik dengan aslinya)
    BER = 0.5  → Acak total (sama seperti tebak-tebakan)
    BER = 1.0  → Terbalik semua
    """
    errors = np.sum(original_bits != extracted_bits)
    ber    = errors / len(original_bits)
    return ber


def calculate_nc(original_logo, extracted_logo):
    """
    NC (Normalized Correlation): Kemiripan antara logo asli dan logo hasil ekstraksi.
    NC = 1.0  → Identik sempurna
    NC = 0.0  → Tidak ada korelasi
    NC < 0.0  → Berlawanan (sangat rusak)
    """
    orig  = original_logo.astype(np.float64).flatten()
    extr  = extracted_logo.astype(np.float64).flatten()

    numerator   = np.sum(orig * extr)
    denominator = np.sqrt(np.sum(orig**2) * np.sum(extr**2))

    if denominator == 0:
        return 0.0
    return numerator / denominator


def load_original_logo(logo_path, size):
    """Load dan binarisasi logo asli untuk perbandingan."""
    img = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    img     = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    _, img_bin = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bits    = np.where(img_bin.flatten() > 127, 1, -1)
    return img_bin, bits


# ==============================================================================
# BAGIAN 5: SIMPAN HASIL PERBANDINGAN (Side-by-Side)
# ==============================================================================
def save_comparison_image(original_logo, extracted_logo, output_path, ber, nc, attack_name=""):
    """
    Simpan gambar perbandingan logo asli vs logo hasil ekstraksi.
    """
    # Resize ke ukuran yang sama untuk display
    disp_size  = (256, 256)
    orig_disp  = cv2.resize(original_logo, disp_size, interpolation=cv2.INTER_NEAREST)
    extr_disp  = cv2.resize(extracted_logo, disp_size, interpolation=cv2.INTER_NEAREST)

    # Konversi ke BGR untuk cv2
    orig_bgr   = cv2.cvtColor(orig_disp, cv2.COLOR_GRAY2BGR)
    extr_bgr   = cv2.cvtColor(extr_disp, cv2.COLOR_GRAY2BGR)

    # Buat panel gabungan (side-by-side)
    gap        = np.ones((256, 20, 3), dtype=np.uint8) * 200
    combined   = np.hstack([orig_bgr, gap, extr_bgr])

    # Tambah padding bawah untuk teks
    padding    = np.ones((70, combined.shape[1], 3), dtype=np.uint8) * 255
    result_img = np.vstack([combined, padding])

    # Tambah label teks
    font  = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(result_img, "Logo Asli",      (60, 285),  font, 0.7, (0,0,0), 2)
    cv2.putText(result_img, "Logo Ekstraksi", (195, 285), font, 0.7, (0,0,0), 2)
    cv2.putText(result_img, f"BER: {ber:.4f}  |  NC: {nc:.4f}  |  {attack_name}",
                (10, 315), font, 0.5, (50, 50, 200), 1)

    cv2.imwrite(output_path, result_img)


# ==============================================================================
# MAIN PROGRAM
# ==============================================================================
def run_decoder(session_name, video_input_name, secret_key_override=None, logo_original_path=None):
    mode_label = "NON-AI SEQUENTIAL" if "Non_AI" in session_name else "AI HYBRID"
    print("\n" + "=" * 60)
    print(f"   STEGO DECODER - {mode_label} VIDEO STEGANOGRAPHY")
    print("   Metode Ekstraksi: Inverse SS + QIM + Majority Voting")
    print("=" * 60)

    # Setup paths dynamically
    session_dir = os.path.join(OUTPUT_DIR, session_name)
    video_input = os.path.join(session_dir, video_input_name)
    key_file    = os.path.join(session_dir, "stego_key.json")
    output_logo = os.path.join(session_dir, "extracted_logo.png")

    # 1. Load Key File
    print(f"\n[1] Membaca Key File: {key_file}")
    embedded_frames, wm_size, total_bits, json_key, delta_qim = load_key_file(key_file)

    secret_key = secret_key_override if secret_key_override is not None else json_key
    if secret_key_override is not None:
        print(f"    -> [WARNING] Menggunakan Kunci Manual (Override): {secret_key}")

    if len(embedded_frames) == 0:
        print("[ERROR] Tidak ada frame yang terdaftar di Key File!")
        return False

    # 2. Buka Video
    video_name = os.path.basename(video_input).replace(".avi", "").replace(".mp4", "")
    print(f"\n[2] Membuka Video: {video_input}")
    cap = cv2.VideoCapture(video_input)
    if not cap.isOpened():
        print(f"[ERROR] Video tidak bisa dibuka!")
        return False

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"    -> Total Frame Video : {total_video_frames}")

    # 3. Ekstraksi dari semua frame yang terdaftar
    print(f"\n[3] Mengekstrak watermark dari {len(embedded_frames)} frame...")
    all_extracted   = []
    valid_frames    = [f for f in embedded_frames if f < total_video_frames]

    if len(valid_frames) == 0:
        print("[ERROR] Tidak ada frame valid di Key File untuk video ini!")
        cap.release()
        return False

    # Baca frame satu per satu, hanya proses yang ada di embedded_frames
    frame_idx    = 0
    frame_set    = set(valid_frames)

    for _ in tqdm(range(total_video_frames), desc="Scanning Video", unit="frame"):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in frame_set:
            bits = extract_bits_from_frame(frame, total_bits, secret_key, delta_qim)
            all_extracted.append(bits)

        frame_idx += 1

    cap.release()
    print(f"    -> Frame berhasil diekstrak : {len(all_extracted)} frame")

    if len(all_extracted) == 0:
        print("[ERROR] Tidak ada frame yang berhasil diekstrak!")
        return False

    # 4. Majority Voting untuk rekonstruksi logo terbaik
    print(f"\n[4] Rekonstruksi Logo (Majority Voting dari {len(all_extracted)} frame)...")
    final_bits    = reconstruct_logo_majority_vote(all_extracted)
    extracted_logo = bits_to_logo(final_bits, wm_size)

    # 5. Simpan logo hasil ekstraksi
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_logo_path = output_logo.replace(".png", f"_{video_name}.png")
    cv2.imwrite(output_logo_path, extracted_logo)
    print(f"    -> Logo tersimpan di: {output_logo_path}")

    # 6. Evaluasi BER & NC (jika logo asli tersedia)
    print(f"\n[5] Evaluasi Kualitas Ekstraksi...")
    logo_to_load = logo_original_path if logo_original_path else LOGO_ORIGINAL
    orig_logo, orig_bits = load_original_logo(logo_to_load, wm_size)
    ber, nc = None, None

    if orig_logo is not None:
        ber = calculate_ber(orig_bits, final_bits)
        nc  = calculate_nc(orig_logo.astype(np.float64), extracted_logo.astype(np.float64))

        print(f"\n{'='*50}")
        print(f"   HASIL EVALUASI DEKODING")
        print(f"{'='*50}")
        print(f"  BER (Bit Error Rate)       : {ber:.4f}  ", end="")
        print("✅ SANGAT BAIK" if ber < 0.01 else ("⚠️ CUKUP" if ber < 0.1 else "❌ BURUK"))
        print(f"  NC  (Normalized Correlation): {nc:.4f}  ", end="")
        print("✅ SANGAT BAIK" if nc > 0.99 else ("⚠️ CUKUP" if nc > 0.90 else "❌ BURUK"))
        print(f"  Jumlah Frame Voting        : {len(all_extracted)} frame")
        print(f"{'='*50}")

        # Simpan gambar perbandingan
        comp_path = output_logo_path.replace(".png", "_comparison.png")
        save_comparison_image(orig_logo, extracted_logo, comp_path, ber, nc, video_name)
        print(f"\n  -> Gambar Perbandingan: {comp_path}")
    else:
        print(f"    [INFO] Logo asli tidak ditemukan, evaluasi BER/NC dilewati.")

    print(f"\n{'='*60}")
    print(f"[SELESAI] Dekoding berhasil!")
    print(f"  -> Logo Ekstraksi : {output_logo_path}")
    print(f"[NEXT] Jalankan 6_benchmarking.py untuk evaluasi lengkap semua serangan.")
    print(f"{'='*60}")
    return True, ber, nc

if __name__ == "__main__":
    # If run natively, extract from video_input name
    parts = VIDEO_INPUT.split(os.sep)
    if "attacked_videos" in parts:
        v_name = os.path.join("attacked_videos", parts[-1])
    else:
        v_name = parts[-1]
    run_decoder(SESSION_NAME, v_name)
