import cv2
import numpy as np
import os
import json
import hashlib
import warnings
from tqdm import tqdm
from datetime import datetime

# Import semua konfigurasi dari pusat
from config import (
    OUTPUT_DIR, OUTPUT_FOURCC, BLOCK_SIZE, ALPHA_SS, DELTA_QIM,
    SECRET_KEY, WATERMARK_SIZE, TARGET_FPS, FRAMES_PER_SEC,
    MIN_RESOLUTION, MAX_RESOLUTION, MIN_DURATION_SEC, MAX_DURATION_SEC
)

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI ENCODER NON-AI
# ==============================================================================
VIDEO_INPUT    = r"F:\TELKOM\Semester 8\TA FINAL\assets\Testing.mp4"
LOGO_INPUT     = r"F:\TELKOM\Semester 8\TA FINAL\assets\Logooo.png"

# Subfolder otomatis diakhiri dengan "_Non_AI" untuk pembeda sesi
SESSION_NAME   = "Testing_1_Non_AI"

SESSION_DIR    = os.path.join(OUTPUT_DIR, SESSION_NAME)
VIDEO_OUTPUT   = os.path.join(SESSION_DIR, "video_stego.avi")
KEY_OUTPUT     = os.path.join(SESSION_DIR, "stego_key.json")

# Batch processing: proses video per N detik agar RAM tidak penuh
BATCH_SECONDS  = 10


# ==============================================================================
# BAGIAN 1: VALIDASI INPUT VIDEO & WATERMARK
# ==============================================================================
def validate_video(cap):
    """Validasi apakah video memenuhi syarat resolusi, FPS, dan durasi."""
    w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps      = cap.get(cv2.CAP_PROP_FPS)
    total_f  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_f / fps if fps > 0 else 0

    print(f"    -> Resolusi   : {w}x{h}")
    print(f"    -> FPS        : {fps:.1f}")
    print(f"    -> Durasi     : {duration:.1f} detik ({total_f} frame)")

    if w < MIN_RESOLUTION[0] or h < MIN_RESOLUTION[1]:
        print(f"[ERROR] Resolusi terlalu kecil! Minimum {MIN_RESOLUTION[0]}x{MIN_RESOLUTION[1]}")
        return False
    if w > MAX_RESOLUTION[0] or h > MAX_RESOLUTION[1]:
        print(f"[WARNING] Resolusi melebihi batas! Akan di-resize ke {MAX_RESOLUTION[0]}x{MAX_RESOLUTION[1]}")
    if duration < MIN_DURATION_SEC:
        print(f"[ERROR] Video terlalu pendek! Minimal {MIN_DURATION_SEC} detik.")
        return False
    if duration > MAX_DURATION_SEC:
        print(f"[WARNING] Video melebihi {MAX_DURATION_SEC} detik. Hanya {MAX_DURATION_SEC} detik pertama yang diproses.")

    return True, w, h, fps, total_f, duration


def prepare_watermark(logo_path):
    """
    Load logo user, konversi ke biner (hitam-putih), resize ke WATERMARK_SIZE.
    Output: array bit bernilai 1 atau -1
    """
    if not os.path.exists(logo_path):
        print(f"[ERROR] Logo tidak ditemukan di: {logo_path}")
        exit()

    img = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, WATERMARK_SIZE, interpolation=cv2.INTER_AREA)

    # Binarisasi: piksel terang = bit 1, piksel gelap = bit -1
    _, img_bin = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bits = np.where(img_bin.flatten() > 127, 1, -1)

    print(f"    -> Ukuran Logo    : {WATERMARK_SIZE[0]}x{WATERMARK_SIZE[1]} piksel")
    print(f"    -> Jumlah Bit     : {len(bits)} bit")

    return bits, img_bin


# ==============================================================================
# BAGIAN 2: HYBRID EMBEDDING (SS + QIM)
# Identik dengan encoder AI - hanya PEMILIHAN FRAME yang berbeda (naif/sekuensial)
# ==============================================================================
def embed_hybrid_frame(frame, logo_bits, alpha=ALPHA_SS, delta=DELTA_QIM, secret_key=SECRET_KEY):
    """
    Menyisipkan bit-bit logo ke SEMUA blok 8x8 dalam frame secara berurutan.
    Rumus Hybrid SS+QIM IDENTIK dengan 3_stego_encoder.py.
    Perbedaan: frame yang dipilih ditentukan secara naif (sequential), bukan AI.
    """
    yuv    = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    y_ch   = yuv[:, :, 0].astype(np.float32)
    h, w   = y_ch.shape
    max_bit = len(logo_bits)

    np.random.seed(secret_key)
    pn_seq = np.random.randn(BLOCK_SIZE, BLOCK_SIZE)
    pn_seq[0, 0] = 0  # Jangan sisipkan ke DC coefficient

    bit_idx = 0
    for y in range(0, h - BLOCK_SIZE + 1, BLOCK_SIZE):
        for x in range(0, w - BLOCK_SIZE + 1, BLOCK_SIZE):
            if bit_idx >= max_bit:
                break

            block = y_ch[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE]
            dct   = cv2.dct(block)
            bit   = logo_bits[bit_idx]

            # --- Spread Spectrum (SS) ---
            dct += alpha * bit * pn_seq

            # --- QIM di koefisien AC frekuensi menengah ---
            for r, c in [(1, 1), (0, 2), (2, 0)]:
                q_idx = np.round(dct[r, c] / delta)
                if bit == 1:
                    if int(q_idx) % 2 != 0:
                        q_idx += 1
                else:
                    if int(q_idx) % 2 == 0:
                        q_idx += 1
                dct[r, c] = q_idx * delta

            y_ch[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE] = cv2.idct(dct)
            bit_idx += 1

        if bit_idx >= max_bit:
            break

    yuv[:, :, 0] = np.clip(y_ch, 0, 255).astype(np.uint8)
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


# ==============================================================================
# BAGIAN 3: SIMPAN KEY FILE (.JSON)
# ==============================================================================
def save_key_file(key_path, video_input, embedded_frame_indices, total_bits_embedded,
                  alpha=ALPHA_SS, delta=DELTA_QIM, secret_key=SECRET_KEY):
    """Format key file identik dengan encoder AI agar kompatibel dengan decoder."""
    key_data = {
        "metadata": {
            "created_at"    : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_source"  : os.path.basename(video_input),
            "total_bits"    : total_bits_embedded,
            "watermark_size": list(WATERMARK_SIZE),
            "method"        : "Non-AI (Sequential)"
        },
        "params": {
            "secret_key"    : secret_key,
            "alpha_ss"      : alpha,
            "delta_qim"     : delta,
            "block_size"    : BLOCK_SIZE,
            "frames_per_sec": FRAMES_PER_SEC
        },
        "embedded_frames": embedded_frame_indices
    }

    os.makedirs(os.path.dirname(key_path), exist_ok=True)
    with open(key_path, "w") as f:
        json.dump(key_data, f, indent=4)

    print(f"    -> Key File disimpan di: {key_path}")


# ==============================================================================
# MAIN PROGRAM ENCODER NON-AI
# ==============================================================================
def run_encoder(session_name, video_input, logo_input, alpha, delta, secret_key=SECRET_KEY):
    print("\n" + "=" * 60)
    print("   STEGO ENCODER (NON-AI) - SELEKSI FRAME SEKUENSIAL")
    print("   Metode: Spread Spectrum + QIM (Sequential Frame Selection)")
    print("   Tanpa Machine Learning - Frame dipilih secara naif")
    print("=" * 60)

    # Setup Paths dynamically
    session_dir  = os.path.join(OUTPUT_DIR, session_name)
    video_output = os.path.join(session_dir, "video_stego.avi")
    key_output   = os.path.join(session_dir, "stego_key.json")

    # 1. Validasi & Persiapan Video
    print(f"\n[1] Membuka Video: {video_input}")
    cap = cv2.VideoCapture(video_input)
    if not cap.isOpened():
        print(f"[ERROR] Video tidak bisa dibuka!")
        return False
    result = validate_video(cap)
    if result is False:
        return False
    _, vid_w, vid_h, vid_fps, total_frames, duration = result
    fps_out = int(vid_fps) if vid_fps > 0 else TARGET_FPS

    # 2. Persiapan Watermark
    print(f"\n[2] Memuat Logo Watermark: {logo_input}")
    logo_bits, logo_bin = prepare_watermark(logo_input)

    # 3. Setup Video Writer
    os.makedirs(session_dir, exist_ok=True)
    print(f"    -> Session Dir  : {session_dir}")
    fourcc = cv2.VideoWriter_fourcc(*OUTPUT_FOURCC)
    writer = cv2.VideoWriter(video_output, fourcc, fps_out, (vid_w, vid_h))

    # 4. Proses Video
    print(f"\n[3] Mulai Proses Encoding (Mode Non-AI - Sequential)...")
    print(f"    -> Strategi     : Pilih {FRAMES_PER_SEC} Frame PERTAMA per Detik (Tanpa AI Scoring)")
    print(f"    -> Batch Size   : {BATCH_SECONDS} Detik per Proses")

    batch_size   = fps_out * BATCH_SECONDS
    buffer       = []
    logo_idx     = 0
    frame_num    = 0
    embedded_frame_indices = []

    pbar = tqdm(total=total_frames, desc="Encoding (Non-AI)", unit="frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            # Proses sisa buffer
            if buffer:
                for f in buffer:
                    writer.write(f)
            break

        buffer.append(frame)
        frame_num += 1
        pbar.update(1)

        if len(buffer) == batch_size:
            # Proses per detik (chunk)
            for i in range(0, len(buffer), fps_out):
                chunk_frames = buffer[i:i + fps_out]

                if len(chunk_frames) < fps_out:
                    for f in chunk_frames:
                        writer.write(f)
                    continue

                # ==============================================================
                # PERBEDAAN UTAMA DARI ENCODER AI:
                # Non-AI: Langsung pilih N frame PERTAMA per detik (indeks 0,1,2,...N-1)
                # Tidak ada scoring, tidak ada Gradient Boosting, tidak ada paralel CPU
                # ==============================================================
                for idx in range(min(FRAMES_PER_SEC, len(chunk_frames))):
                    chunk_frames[idx] = embed_hybrid_frame(
                        chunk_frames[idx], logo_bits, alpha, delta, secret_key=secret_key
                    )
                    abs_frame_idx = (frame_num - batch_size) + i + idx
                    embedded_frame_indices.append(abs_frame_idx)

                logo_idx = len(logo_bits)

                for f in chunk_frames:
                    writer.write(f)

            buffer = []

    pbar.close()

    # 5. Simpan Key File
    print(f"\n[4] Menyimpan Key File...")
    save_key_file(key_output, video_input, embedded_frame_indices, logo_idx, alpha, delta, secret_key=secret_key)

    # 6. Bersih-bersih
    cap.release()
    writer.release()

    # 7. Ringkasan
    print(f"\n{'='*60}")
    print(f"[SELESAI] Encoding Non-AI Berhasil!")
    print(f"  -> Video Output (Non-AI) : {video_output}")
    print(f"  -> Key File (Non-AI)     : {key_output}")
    print(f"  -> Frame Disisipi        : {len(embedded_frame_indices)} frame (Sekuensial)")
    print(f"  -> Catatan               : Frame dipilih tanpa analisis kualitas AI")
    if len(embedded_frame_indices) == 0:
        print(f"  -> [WARNING] Tidak ada frame yang disisipi!")
    else:
        print(f"  -> [OK] Logo berhasil disisipi ke {len(embedded_frame_indices)} frame!")
    print(f"{'='*60}")
    return True


if __name__ == "__main__":
    run_encoder(SESSION_NAME, VIDEO_INPUT, LOGO_INPUT, ALPHA_SS, DELTA_QIM, SECRET_KEY)
