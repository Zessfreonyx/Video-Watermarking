import cv2
import numpy as np
import pandas as pd
import os
import random
import warnings
from skimage.measure import shannon_entropy
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI UTAMA
# Disesuaikan dengan skenario aplikasi nyata:
#   - User upload video resolusi 360p hingga 1080p, FPS standar 30
#   - Watermark berupa gambar Logo Binary ukuran 64x64 piksel (4.096 bit)
#   - Target video output: .avi (MJPG) agar tidak ada lossy compression
#   - Harus tahan serangan: kompresi sosmed, noise transmisi, resize platform
# ==============================================================================
BOSSBASE_PATH   = r"F:\TELKOM\Semester 8\TA FINAL\data\BOSSbase_1.01"
OUTPUT_CSV      = r"F:\TELKOM\Semester 8\TA FINAL\data\dataset_stegoV2.csv"

# --- Konfigurasi Dataset ---
BLOCK_SIZE      = 8    # Blok 8x8: standar domain DCT (sama dengan standar JPEG/video codec)
NUM_IMAGES      = 500  # 500 gambar BOSSbase: cukup variatif tanpa memberatkan proses
BLOCKS_PER_IMG  = 200  # 200 blok/gambar → total 100.000 baris data (sweet spot)
RANDOM_SEED     = 42   # Seed tetap agar hasil dataset bisa direproduksi

# --- Parameter Hybrid Embedding ---
# Nilai ALPHA dan DELTA harus SAMA PERSIS dengan yang dipakai di Encoder nanti!
# Disesuaikan agar kuat menembus serangan JPEG Q=50 (serangan paling berat)
ALPHA_SS        = 20   # Dinaikkan dari 15 → 20: lebih tahan JPEG berat & noise
DELTA_QIM       = 30   # Dinaikkan dari 25 → 30: lebih tahan scaling & kompresi
SECRET_KEY      = 999  # Kunci PN-Sequence (harus sama antara Encoder & Decoder)

# --- Konfigurasi Watermark (Harus konsisten dengan Encoder & Decoder) ---
WATERMARK_SIZE  = (64, 64)  # Ukuran logo yang akan disisipkan user (64x64 = 4.096 bit)

# --- Parameter Multi-Attack Simulation ---
# Merepresentasikan serangan nyata yang terjadi di skenario penggunaan aplikasi:
ATTACK_JPEG_LEVELS  = [90, 70, 50] # Simulasi: kompresi ringan, sosmed, platform agresif
ATTACK_NOISE_STD    = 8            # Dinaikkan dari 5 → 8: simulasi noise transmisi lebih realistis
ATTACK_RESIZE_SCALE = 0.5          # Resize 50%: simulasi platform yang paksa kompres resolusi
BER_THRESHOLD       = 0.0          # Harus sempurna: blok Label=1 hanya jika lolos SEMUA serangan

# ==============================================================================
# BAGIAN 1: EKSTRAKSI FITUR DARI BLOK 8x8
# ==============================================================================
def extract_features(block):
    """
    Mengambil 5 fitur statistik dari satu blok 8x8.
    Ini adalah 'mata' AI untuk melihat karakteristik sebuah blok.
    """
    # 1. Entropy: Kerumitan/kompleksitas tekstur blok
    entropy = shannon_entropy(block)

    # 2. Variance: Seberapa bervariasi nilai pixel di blok ini
    variance = np.var(block)

    # 3. Mean: Rata-rata kecerahan blok
    mean_val = np.mean(block)

    # 4. Edge Density: Kerapatan tepi menggunakan Sobel filter
    block_f = np.float32(block)
    sobelx  = cv2.Sobel(block_f, cv2.CV_64F, 1, 0, ksize=3)
    sobely  = cv2.Sobel(block_f, cv2.CV_64F, 0, 1, ksize=3)
    edge_density = np.mean(np.sqrt(sobelx**2 + sobely**2))

    # 5. DCT High-Freq Energy: Energi di frekuensi tinggi domain DCT
    dct       = cv2.dct(block_f)
    dct_energy = np.sum(np.abs(dct)) - np.abs(dct[0, 0])  # Hilangkan DC component

    return [entropy, variance, mean_val, edge_density, dct_energy]


# ==============================================================================
# BAGIAN 2: SIMULASI PENYISIPAN HYBRID (SS + QIM)
# ==============================================================================
def embed_hybrid(block, bit, alpha=ALPHA_SS, delta=DELTA_QIM, key=SECRET_KEY):
    """
    Menyisipkan 1 bit ke dalam blok 8x8 menggunakan metode Hybrid (SS + QIM).
    SS  : Digunakan di koefisien frekuensi rendah (tahan banting/robust).
    QIM : Digunakan di koefisien frekuensi menengah (kapasitas besar).
    bit : 1 atau -1
    """
    block_f = np.float32(block)
    dct     = cv2.dct(block_f)

    # --- Spread Spectrum (SS) di zona frekuensi rendah ---
    np.random.seed(key)
    pn_sequence = np.random.randn(8, 8)
    dct += alpha * bit * pn_sequence  # Rumus SS: Y' = Y + (alpha * bit * PN)

    # --- QIM di koefisien AC frekuensi menengah (posisi [1,1] dan [0,2]) ---
    for r, c in [(1, 1), (0, 2), (2, 0)]:
        coeff     = dct[r, c]
        q_index   = np.round(coeff / delta)          # Kuantisasi
        if bit == 1:
            if int(q_index) % 2 != 0:
                q_index += 1                          # Paksa jadi genap
        else:
            if int(q_index) % 2 == 0:
                q_index += 1                          # Paksa jadi ganjil
        dct[r, c] = q_index * delta

    stego_block = cv2.idct(dct)
    return np.clip(stego_block, 0, 255).astype(np.uint8)


# ==============================================================================
# BAGIAN 3: MULTI-ATTACK SIMULATION
# Blok harus lolos SEMUA serangan ini untuk dapat Label=1
# ==============================================================================
def attack_jpeg(block, quality):
    """
    Serangan 1: Kompresi JPEG.
    Mensimulasikan video yang dikirim lewat sosial media / dikompres.
    quality=90 → ringan | quality=70 → sedang | quality=50 → berat
    """
    _, encoded = cv2.imencode('.jpg', block, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def attack_gaussian_noise(block, std=ATTACK_NOISE_STD):
    """
    Serangan 2: Gaussian Noise.
    Mensimulasikan video yang mengalami gangguan sinyal/transmisi.
    """
    noise   = np.random.normal(0, std, block.shape).astype(np.int16)
    noisy   = np.clip(block.astype(np.int16) + noise, 0, 255)
    return noisy.astype(np.uint8)


def attack_resize(block, scale=ATTACK_RESIZE_SCALE):
    """
    Serangan 3: Resizing (Scale Down lalu Scale Up).
    Mensimulasikan video yang di-resize (misal diupload ke platform yang kompres resolusi).
    """
    h, w      = block.shape
    small_h   = max(1, int(h * scale))
    small_w   = max(1, int(w * scale))
    shrunken  = cv2.resize(block, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    restored  = cv2.resize(shrunken, (w, h), interpolation=cv2.INTER_LINEAR)
    return restored


def run_all_attacks(stego_block, secret_bit):
    """
    Menjalankan SEMUA serangan pada satu blok stego.
    Return: True jika LOLOS SEMUA serangan, False jika GAGAL salah satunya.
    """
    attack_results = []

    # --- Serangan JPEG di 3 level kualitas ---
    for quality in ATTACK_JPEG_LEVELS:
        attacked      = attack_jpeg(stego_block, quality)
        extracted_bit = extract_hybrid(attacked)
        ber           = 0 if extracted_bit == secret_bit else 1
        attack_results.append((f"JPEG_Q{quality}", ber))

    # --- Serangan Gaussian Noise ---
    attacked      = attack_gaussian_noise(stego_block)
    extracted_bit = extract_hybrid(attacked)
    ber           = 0 if extracted_bit == secret_bit else 1
    attack_results.append(("Gaussian_Noise", ber))

    # --- Serangan Resize ---
    attacked      = attack_resize(stego_block)
    extracted_bit = extract_hybrid(attacked)
    ber           = 0 if extracted_bit == secret_bit else 1
    attack_results.append(("Resize", ber))

    # Label = 1 hanya jika BER = 0 di SEMUA serangan
    all_passed = all(ber <= BER_THRESHOLD for _, ber in attack_results)
    return all_passed


# ==============================================================================
# BAGIAN 4: EKSTRAKSI BIT DARI BLOK (DECODER SEDERHANA)
# ==============================================================================
def extract_hybrid(block, key=SECRET_KEY, delta=DELTA_QIM):
    """
    Mengekstrak 1 bit dari blok yang sudah disisipkan (dan sudah diserang).
    Gabungan voting dari SS dan QIM.
    """
    block_f = np.float32(block)
    dct     = cv2.dct(block_f)

    # --- Dekode SS: Hitung korelasi dengan PN sequence ---
    np.random.seed(key)
    pn_sequence = np.random.randn(8, 8)
    ss_score    = np.sum(dct * pn_sequence)
    bit_ss      = 1 if ss_score > 0 else -1

    # --- Dekode QIM: Cek paritas koefisien ---
    qim_votes = []
    for r, c in [(1, 1), (0, 2), (2, 0)]:
        q_index = int(np.round(dct[r, c] / delta))
        qim_votes.append(1 if q_index % 2 == 0 else -1)
    bit_qim = 1 if sum(qim_votes) >= 0 else -1

    # --- Majority Voting antara SS dan QIM ---
    final_bit = 1 if (bit_ss + bit_qim) >= 0 else -1
    return final_bit


# ==============================================================================
# BAGIAN 5: PROSES UTAMA LABELING
# ==============================================================================
def process_image(img_path):
    """
    Memproses satu gambar: memotong jadi blok acak, menyisipkan,
    menyerang, dan mengekstrak. Lalu menentukan label tiap blok.
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []

    h, w = img.shape
    rows_data = []

    # Ambil semua posisi blok yang valid
    valid_positions = [
        (y, x)
        for y in range(0, h - BLOCK_SIZE + 1, BLOCK_SIZE)
        for x in range(0, w - BLOCK_SIZE + 1, BLOCK_SIZE)
    ]

    # Sampling acak sejumlah BLOCKS_PER_IMG
    sampled = random.sample(valid_positions, min(BLOCKS_PER_IMG, len(valid_positions)))

    for (y, x) in sampled:
        block = img[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE]

        # 1. Ekstrak fitur dari blok original
        features = extract_features(block)

        # 2. Sisipkan 1 bit (+1) pakai metode Hybrid SS+QIM
        secret_bit  = 1
        stego_block = embed_hybrid(block, secret_bit)

        # 3. Jalankan SEMUA Serangan & Tentukan Label
        #    Label=1 hanya jika lolos JPEG(90,70,50) + Gaussian Noise + Resize
        passed_all = run_all_attacks(stego_block, secret_bit)
        label      = 1 if passed_all else 0

        rows_data.append(features + [label])

    return rows_data


# ==============================================================================
# MAIN PROGRAM
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("   DATASET LABELING - AI HYBRID VIDEO STEGANOGRAPHY")
    print("=" * 60)

    # Cek apakah folder BOSSbase ada
    if not os.path.exists(BOSSBASE_PATH):
        print(f"[ERROR] Folder BOSSbase tidak ditemukan di: {BOSSBASE_PATH}")
        exit()

    # Ambil semua file gambar dari folder BOSSbase
    all_images = [
        os.path.join(BOSSBASE_PATH, f)
        for f in os.listdir(BOSSBASE_PATH)
        if f.lower().endswith(('.pgm', '.png', '.jpg', '.bmp'))
    ]

    print(f"[INFO] Total gambar ditemukan : {len(all_images)}")
    print(f"[INFO] Gambar yang diproses   : {min(NUM_IMAGES, len(all_images))}")
    print(f"[INFO] Blok per gambar        : {BLOCKS_PER_IMG}")
    print(f"[INFO] Estimasi total data    : ~{min(NUM_IMAGES, len(all_images)) * BLOCKS_PER_IMG} baris")
    print(f"[INFO] Mode Serangan          : Multi-Attack (JPEG x3 + Noise + Resize)")
    print("-" * 60)

    # Sampling gambar secara acak
    random.seed(RANDOM_SEED)
    selected_images = random.sample(all_images, min(NUM_IMAGES, len(all_images)))

    # Proses semua gambar yang dipilih
    all_rows = []
    for img_path in tqdm(selected_images, desc="Memproses Gambar", unit="img"):
        rows = process_image(img_path)
        all_rows.extend(rows)

    # Simpan ke CSV
    columns = ["Entropy", "Variance", "Mean", "Edge_Density", "DCT_Energy", "Label"]
    df = pd.DataFrame(all_rows, columns=columns)

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # Statistik output
    print("\n" + "=" * 60)
    print("[SELESAI] Dataset berhasil dibuat!")
    print(f"  -> Total Baris : {len(df)}")
    print(f"  -> Label 1 (Robust)     : {df['Label'].sum()} ({df['Label'].mean()*100:.1f}%)")
    print(f"  -> Label 0 (Tidak Robust): {len(df) - df['Label'].sum()} ({(1-df['Label'].mean())*100:.1f}%)")
    print(f"  -> File CSV disimpan di  : {OUTPUT_CSV}")
    print("=" * 60)
