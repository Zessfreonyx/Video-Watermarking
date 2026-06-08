import cv2
import numpy as np
import joblib
import os
import json
import hashlib
import warnings
from tqdm import tqdm
from datetime import datetime
from joblib import Parallel, delayed

# Import semua konfigurasi dari pusat
from config import (
    MODEL_PATHS, OUTPUT_DIR, OUTPUT_FOURCC, OUTPUT_EXTENSION,
    BLOCK_SIZE, ALPHA_SS, DELTA_QIM, SECRET_KEY,
    WATERMARK_SIZE, TARGET_FPS, FRAMES_PER_SEC,
    MIN_RESOLUTION, MAX_RESOLUTION, MIN_DURATION_SEC, MAX_DURATION_SEC
)

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI ENCODER
# ==============================================================================
VIDEO_INPUT    = r"F:\TELKOM\Semester 8\TA FINAL\assets\Testing.mp4"
LOGO_INPUT     = r"F:\TELKOM\Semester 8\TA FINAL\assets\Logooo.png"

# *** GANTI INI SETIAP KALI TESTING BARU ***
# Contoh: "Testing_1", "Testing_2", "Alpha20_Delta30", "Video_Foreman", dll.
SESSION_NAME   = "Testing_1"

# Output otomatis masuk ke subfolder session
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
    w          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h          = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps        = cap.get(cv2.CAP_PROP_FPS)
    total_f    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration   = total_f / fps if fps > 0 else 0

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
# BAGIAN 2: EKSTRAKSI FITUR (untuk AI Frame Selector)
# ==============================================================================
def extract_features_for_frame(frame):
    """
    Ekstrak fitur dari SEMUA blok 8x8 dalam satu frame.
    Return: array fitur per blok, dan list posisi (y,x) tiap blok.
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w    = gray.shape
    features_list = []
    positions     = []

    for y in range(0, h - BLOCK_SIZE + 1, BLOCK_SIZE):
        for x in range(0, w - BLOCK_SIZE + 1, BLOCK_SIZE):
            block   = gray[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE]
            block_f = np.float32(block)

            # Variance (fitur paling dominan - 62% importance)
            variance = np.var(block)

            # Edge Density
            sx = cv2.Sobel(block_f, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(block_f, cv2.CV_64F, 0, 1, ksize=3)
            edge_density = np.mean(np.sqrt(sx**2 + sy**2))

            # DCT Energy
            dct        = cv2.dct(block_f)
            dct_energy = np.sum(np.abs(dct)) - np.abs(dct[0, 0])

            # Entropy
            hist       = cv2.calcHist([block], [0], None, [256], [0, 256]).flatten()
            hist      += 1e-10
            prob       = hist / hist.sum()
            entropy    = -np.sum(prob * np.log2(prob))

            # Mean
            mean_val   = np.mean(block)

            features_list.append([entropy, variance, mean_val, edge_density, dct_energy])
            positions.append((y, x))

    return np.array(features_list), positions


# ==============================================================================
# BAGIAN 3: AI FRAME SCORING (Gradient Boosting)
# ==============================================================================
def score_frame(frame, model, scaler=None):
    """
    Gunakan model AI untuk menghitung 'skor kepantasan' setiap frame.
    Skor = jumlah blok yang diprediksi Robust (Label=1) oleh model.
    scaler: StandardScaler opsional (digunakan untuk SVM).
    Return: skor (int), label_map per blok (array), posisi blok
    """
    features, positions = extract_features_for_frame(frame)
    if len(features) == 0:
        return 0, [], []

    if scaler is not None:
        features = scaler.transform(features)

    predictions = model.predict(features)
    score       = int(np.sum(predictions))

    return score, predictions, positions


# ==============================================================================
# BAGIAN 4: HYBRID EMBEDDING (SS + QIM)
# ==============================================================================
def embed_hybrid_frame(frame, logo_bits, alpha=ALPHA_SS, delta=DELTA_QIM, secret_key=SECRET_KEY):
    """
    Menyisipkan bit-bit logo ke SEMUA blok 8x8 dalam frame secara berurutan.
    AI digunakan hanya untuk MEMILIH FRAME terbaik, bukan memilih blok.
    Dengan embed ke semua blok, Decoder bisa ekstrak secara berurutan tanpa
    membutuhkan label_map → menghindari desync antara Encoder dan Decoder.
    Return: frame yang sudah disisipkan watermark.
    """
    yuv    = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    y_ch   = yuv[:, :, 0].astype(np.float32)
    h, w   = y_ch.shape
    max_bit = len(logo_bits)

    np.random.seed(secret_key)
    pn_seq = np.random.randn(BLOCK_SIZE, BLOCK_SIZE)
    pn_seq[0, 0] = 0  # Jangan sisipkan ke DC coefficient agar tidak merusak gambar & SS score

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
# BAGIAN 5: HITUNG HASH VIDEO (untuk Key File)
# ==============================================================================
def compute_video_hash(video_path):
    """Hitung SHA256 dari file video untuk verifikasi keaslian di Decoder."""
    sha256 = hashlib.sha256()
    with open(video_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# ==============================================================================
# BAGIAN 6: SIMPAN KEY FILE (.JSON)
# ==============================================================================
def save_key_file(key_path, video_input, embedded_frame_indices, total_bits_embedded, alpha=ALPHA_SS, delta=DELTA_QIM, secret_key=SECRET_KEY):
    """
    Menyimpan informasi penyisipan ke file JSON.
    File ini WAJIB disimpan user untuk proses Decoding.
    """
    key_data = {
        "metadata": {
            "created_at"    : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_source"  : os.path.basename(video_input),
            "total_bits"    : total_bits_embedded,
            "watermark_size": list(WATERMARK_SIZE)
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
# MAIN PROGRAM
# ==============================================================================
def run_encoder(session_name, video_input, logo_input, alpha, delta,
                secret_key=SECRET_KEY, ai_model_name="Gradient Boosting"):
    print("\n" + "=" * 60)
    print(f"   STEGO ENCODER - AI HYBRID VIDEO STEGANOGRAPHY")
    print(f"   Model AI    : {ai_model_name}")
    print("   Metode      : Spread Spectrum + QIM (DCT Domain)")
    print("=" * 60)

    # Setup Paths dynamically
    session_dir  = os.path.join(OUTPUT_DIR, session_name)
    video_output = os.path.join(session_dir, "video_stego.avi")
    key_output   = os.path.join(session_dir, "stego_key.json")

    # 1. Load Model AI sesuai pilihan
    model_path = MODEL_PATHS.get(ai_model_name, MODEL_PATHS["Gradient Boosting"])
    print(f"\n[1] Memuat Model AI: {ai_model_name}")
    print(f"    -> Path: {model_path}")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model '{ai_model_name}' belum dilatih! Jalankan dulu 2_train_models.py")
        return False

    loaded = joblib.load(model_path)
    # SVM disimpan sebagai dict {model, scaler}, model lain langsung objek
    if isinstance(loaded, dict) and "model" in loaded:
        model  = loaded["model"]
        scaler = loaded["scaler"]
        print(f"    -> Model + Scaler berhasil dimuat! (SVM mode)")
    else:
        model  = loaded
        scaler = None
        print(f"    -> Model berhasil dimuat!")

    # 2. Validasi & Persiapan Video
    print(f"\n[2] Membuka Video: {video_input}")
    cap = cv2.VideoCapture(video_input)
    if not cap.isOpened():
        print(f"[ERROR] Video tidak bisa dibuka!")
        return False
    result = validate_video(cap)
    if result is False:
        return False
    _, vid_w, vid_h, vid_fps, total_frames, duration = result
    fps_out = int(vid_fps) if vid_fps > 0 else TARGET_FPS

    # 3. Persiapan Watermark
    print(f"\n[3] Memuat Logo Watermark: {logo_input}")
    logo_bits, logo_bin = prepare_watermark(logo_input)

    # 4. Setup Video Writer
    os.makedirs(session_dir, exist_ok=True)
    print(f"    -> Session Dir  : {session_dir}")
    fourcc = cv2.VideoWriter_fourcc(*OUTPUT_FOURCC)
    writer = cv2.VideoWriter(video_output, fourcc, fps_out, (vid_w, vid_h))

    # 5. Proses Video (Per Batch)
    print(f"\n[4] Mulai Proses Encoding...")
    print(f"    -> Strategi     : Top {FRAMES_PER_SEC} Frame Terbaik per Detik")
    print(f"    -> Batch Size   : {BATCH_SECONDS} Detik per Proses")

    batch_size   = fps_out * BATCH_SECONDS
    buffer       = []
    logo_idx     = 0
    frame_num    = 0
    embedded_frame_indices = []

    pbar = tqdm(total=total_frames, desc="Encoding", unit="frame")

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
            # A. Scoring semua frame dalam batch secara paralel
            results = Parallel(n_jobs=-1)(
                delayed(score_frame)(frm, model, scaler) for frm in buffer
            )

            # B. Proses per detik (chunk)
            for i in range(0, len(buffer), fps_out):
                chunk_frames   = buffer[i:i + fps_out]
                chunk_results  = results[i:i + fps_out]

                if len(chunk_frames) < fps_out:
                    for f in chunk_frames:
                        writer.write(f)
                    continue

                # Ranking frame: urutkan dari skor tertinggi
                candidates = sorted(
                    [(idx, score, preds, positions)
                     for idx, (score, preds, positions) in enumerate(chunk_results)],
                    key=lambda x: x[1], reverse=True
                )

                # Pilih Top N frame juara
                top_frames = candidates[:FRAMES_PER_SEC]
                top_indices = {idx for idx, _, _, _ in top_frames}

                # Embedding ke frame juara (REDUNDANT - setiap frame dapat logo penuh)
                for idx, score, label_map, positions in top_frames:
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

    # 6. Simpan Key File
    print(f"\n[5] Menyimpan Key File...")
    save_key_file(key_output, video_input, embedded_frame_indices, logo_idx, alpha, delta, secret_key=secret_key)

    # 7. Bersih-bersih
    cap.release()
    writer.release()

    # 8. Ringkasan
    print(f"\n{'='*60}")
    print(f"[SELESAI] Encoding berhasil!")
    print(f"  -> Video Output        : {video_output}")
    print(f"  -> Key File            : {key_output}")
    print(f"  -> Ukuran Logo         : {len(logo_bits)} bit ({WATERMARK_SIZE[0]}x{WATERMARK_SIZE[1]}px)")
    print(f"  -> Frame Disisipi      : {len(embedded_frame_indices)} frame (Redundant)")
    print(f"  -> Strategi            : Setiap frame menyimpan 1 salinan logo penuh")
    if len(embedded_frame_indices) == 0:
        print(f"  -> [WARNING] Tidak ada frame yang disisipi! Coba video resolusi lebih tinggi.")
    else:
        print(f"  -> [OK] Logo berhasil disisipi ke {len(embedded_frame_indices)} frame!")
        print(f"  -> [OK] Semakin banyak frame = Watermark semakin tahan serangan!")
    print(f"{'='*60}")
    return True


if __name__ == "__main__":
    run_encoder(SESSION_NAME, VIDEO_INPUT, LOGO_INPUT, ALPHA_SS, DELTA_QIM, SECRET_KEY)
