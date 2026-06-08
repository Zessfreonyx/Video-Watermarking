import cv2
import numpy as np
import os
import json
import shutil
import warnings
from tqdm import tqdm

from config import OUTPUT_DIR

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI ATTACK SIMULATION
# ==============================================================================
# *** GANTI SESSION_NAME sesuai sesi yang ingin diserang ***
SESSION_NAME  = "Testing_Web_4"   # Harus sama dengan yang dipakai di Encoder!

SESSION_DIR   = os.path.join(OUTPUT_DIR, SESSION_NAME)
VIDEO_STEGO   = os.path.join(SESSION_DIR, "video_stego.avi")
ATTACK_DIR    = os.path.join(SESSION_DIR, "attacked_videos")

# Daftar semua serangan yang akan dijalankan
# Format: (nama_serangan, nama_file_output, parameter)
ATTACK_LIST = [
    ("JPEG Compression Q=90",   "attack_jpeg_q90.avi",  {"type": "jpeg",   "quality": 90}),
    ("JPEG Compression Q=70",   "attack_jpeg_q70.avi",  {"type": "jpeg",   "quality": 70}),
    ("JPEG Compression Q=50",   "attack_jpeg_q50.avi",  {"type": "jpeg",   "quality": 50}),
    ("Gaussian Noise std=5",    "attack_noise_5.avi",   {"type": "noise",  "std": 5}),
    ("Gaussian Noise std=10",   "attack_noise_10.avi",  {"type": "noise",  "std": 10}),
    ("Gaussian Noise std=20",   "attack_noise_20.avi",  {"type": "noise",  "std": 20}),
    ("Resize Scale 0.75",       "attack_resize_75.avi", {"type": "resize", "scale": 0.75}),
    ("Resize Scale 0.50",       "attack_resize_50.avi", {"type": "resize", "scale": 0.50}),
    ("Gaussian Blur k=3",       "attack_blur_3.avi",    {"type": "blur",   "kernel": 3}),
    ("Gaussian Blur k=5",       "attack_blur_5.avi",    {"type": "blur",   "kernel": 5}),
    ("Salt & Pepper d=0.01",    "attack_sp_001.avi",    {"type": "salt_pepper", "density": 0.01}),
    ("Salt & Pepper d=0.05",    "attack_sp_005.avi",    {"type": "salt_pepper", "density": 0.05}),
    ("Frame Dropping 10%",      "attack_framedrop.avi", {"type": "framedrop", "ratio": 0.10}),
    ("Brightness +30",          "attack_bright.avi",    {"type": "brightness", "delta": 30}),
    ("Brightness -30",          "attack_dark.avi",      {"type": "brightness", "delta": -30}),
]


# ==============================================================================
# FUNGSI-FUNGSI SERANGAN (Per Frame)
# ==============================================================================

def apply_jpeg(frame, quality):
    """Serangan kompresi JPEG — simulasi video dikirim via sosmed."""
    _, enc  = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return decoded


def apply_gaussian_noise(frame, std):
    """Serangan noise acak — simulasi gangguan sinyal transmisi."""
    noise   = np.random.normal(0, std, frame.shape).astype(np.int16)
    noisy   = np.clip(frame.astype(np.int16) + noise, 0, 255)
    return noisy.astype(np.uint8)


def apply_resize(frame, scale):
    """Serangan resize — simulasi platform yang kompres resolusi."""
    h, w     = frame.shape[:2]
    small_h  = max(1, int(h * scale))
    small_w  = max(1, int(w * scale))
    shrunken = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    restored = cv2.resize(shrunken, (w, h), interpolation=cv2.INTER_LINEAR)
    return restored


def apply_blur(frame, kernel):
    """Serangan Gaussian Blur — simulasi video yang di-smooth/diperhalus."""
    k = kernel if kernel % 2 == 1 else kernel + 1  # Kernel harus ganjil
    return cv2.GaussianBlur(frame, (k, k), 0)


def apply_salt_pepper(frame, density):
    """Serangan Salt & Pepper — simulasi kerusakan pixel acak."""
    result     = frame.copy()
    total_px   = frame.shape[0] * frame.shape[1]
    num_salt   = int(total_px * density / 2)
    num_pepper = int(total_px * density / 2)

    # Salt (pixel putih)
    coords = [np.random.randint(0, i, num_salt) for i in frame.shape[:2]]
    result[coords[0], coords[1]] = 255

    # Pepper (pixel hitam)
    coords = [np.random.randint(0, i, num_pepper) for i in frame.shape[:2]]
    result[coords[0], coords[1]] = 0

    return result


def apply_framedrop(frame, idx, ratio):
    """
    Serangan Frame Dropping — beberapa frame dihilangkan dan diganti frame sebelumnya.
    Simulasi: packet loss saat streaming video.
    """
    np.random.seed(idx)
    if np.random.rand() < ratio:
        return None  # Frame ini di-drop
    return frame


def apply_brightness(frame, delta):
    """Serangan perubahan kecerahan — simulasi perbedaan display/monitor."""
    adjusted = np.clip(frame.astype(np.int16) + delta, 0, 255)
    return adjusted.astype(np.uint8)


# ==============================================================================
# FUNGSI UTAMA: PROSES SATU SERANGAN
# ==============================================================================
def process_attack(video_in, video_out, attack_name, params):
    """
    Membaca video stego, menerapkan satu jenis serangan frame-per-frame,
    dan menyimpan hasilnya sebagai video baru.
    """
    cap = cv2.VideoCapture(video_in)
    if not cap.isOpened():
        print(f"    [ERROR] Tidak bisa membuka video: {video_in}")
        return False

    w          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h          = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps        = cap.get(cv2.CAP_PROP_FPS)
    total_f    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    writer = cv2.VideoWriter(video_out, fourcc, fps, (w, h))

    attack_type  = params["type"]
    prev_frame   = None
    frame_idx    = 0

    for _ in tqdm(range(total_f), desc=f"  {attack_name[:30]:<30}", unit="f", leave=False):
        ret, frame = cap.read()
        if not ret:
            break

        # Terapkan serangan sesuai tipe
        if attack_type == "jpeg":
            attacked = apply_jpeg(frame, params["quality"])
        elif attack_type == "noise":
            attacked = apply_gaussian_noise(frame, params["std"])
        elif attack_type == "resize":
            attacked = apply_resize(frame, params["scale"])
        elif attack_type == "blur":
            attacked = apply_blur(frame, params["kernel"])
        elif attack_type == "salt_pepper":
            attacked = apply_salt_pepper(frame, params["density"])
        elif attack_type == "framedrop":
            result = apply_framedrop(frame, frame_idx, params["ratio"])
            attacked = prev_frame if result is None and prev_frame is not None else frame
        elif attack_type == "brightness":
            attacked = apply_brightness(frame, params["delta"])
        else:
            attacked = frame

        if attacked is None:
            attacked = frame

        writer.write(attacked)
        prev_frame = attacked
        frame_idx += 1

    cap.release()
    writer.release()
    return True


# ==============================================================================
# MAIN PROGRAM
# ==============================================================================
def run_attacks(session_name, attacks_to_run=ATTACK_LIST):
    mode_label = "NON-AI SEQUENTIAL" if "Non_AI" in session_name else "AI HYBRID"
    print("\n" + "=" * 60)
    print(f"   ATTACK SIMULATION - {mode_label} VIDEO STEGANOGRAPHY")
    print(f"   Total Serangan: {len(attacks_to_run)} jenis")
    print("=" * 60)

    # Setup Paths dynamically
    session_dir = os.path.join(OUTPUT_DIR, session_name)
    video_stego = os.path.join(session_dir, "video_stego.avi")
    attack_dir  = os.path.join(session_dir, "attacked_videos")

    # Cek video stego
    if not os.path.exists(video_stego):
        print(f"[ERROR] Video stego tidak ditemukan: {video_stego}")
        print(f"        Jalankan dulu 3_stego_encoder.py!")
        return False

    # Buat folder output serangan
    os.makedirs(attack_dir, exist_ok=True)
    print(f"\n[INFO] Video Stego   : {video_stego}")
    print(f"[INFO] Output Folder : {attack_dir}")
    print(f"[INFO] Menjalankan {len(attacks_to_run)} simulasi serangan...\n")

    # Jalankan semua serangan satu per satu
    results = []
    for i, (name, filename, params) in enumerate(attacks_to_run, 1):
        out_path = os.path.join(attack_dir, filename)
        print(f"[{i:02d}/{len(attacks_to_run)}] Serangan: {name}")

        success = process_attack(video_stego, out_path, name, params)

        size_mb = os.path.getsize(out_path) / (1024 * 1024) if success else 0
        status  = f"✓ ({size_mb:.1f} MB)" if success else "✗ GAGAL"
        results.append((name, filename, status))
        print(f"         -> Output: {filename} {status}")

    # Ringkasan
    print("\n" + "=" * 60)
    print("[SELESAI] Semua serangan selesai!")
    print(f"\n{'No.':<5} {'Serangan':<35} {'Status'}")
    print("-" * 60)
    for i, (name, fname, status) in enumerate(results, 1):
        print(f"{i:<5} {name:<35} {status}")
    print("=" * 60)
    print(f"\n[INFO] Semua video attacked tersimpan di:")
    print(f"       {attack_dir}")
    print(f"\n[NEXT] Jalankan 5_stego_decoder.py untuk mengekstrak watermark")
    print(f"       dari masing-masing video attacked di atas.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    run_attacks(SESSION_NAME, ATTACK_LIST)
