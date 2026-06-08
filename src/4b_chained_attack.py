import cv2
import numpy as np
import os
import warnings
from tqdm import tqdm

from config import OUTPUT_DIR

warnings.filterwarnings("ignore")

# ==============================================================================
# FUNGSI-FUNGSI SERANGAN (Per Frame)
# ==============================================================================
def apply_jpeg(frame, quality):
    """Serangan kompresi JPEG"""
    _, enc  = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return decoded

def apply_gaussian_noise(frame, std):
    """Serangan noise acak"""
    noise   = np.random.normal(0, std, frame.shape).astype(np.int16)
    noisy   = np.clip(frame.astype(np.int16) + noise, 0, 255)
    return noisy.astype(np.uint8)

def apply_resize(frame, scale):
    """Serangan resize down and up"""
    h, w     = frame.shape[:2]
    small_h  = max(1, int(h * scale))
    small_w  = max(1, int(w * scale))
    shrunken = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    restored = cv2.resize(shrunken, (w, h), interpolation=cv2.INTER_LINEAR)
    return restored

def apply_blur(frame, kernel):
    """Serangan Gaussian Blur"""
    k = kernel if kernel % 2 == 1 else kernel + 1
    return cv2.GaussianBlur(frame, (k, k), 0)

def apply_brightness(frame, delta):
    """Serangan perubahan kecerahan"""
    adjusted = np.clip(frame.astype(np.int16) + delta, 0, 255)
    return adjusted.astype(np.uint8)

# ==============================================================================
# FUNGSI UTAMA: PROSES CHAINED ATTACK
# ==============================================================================
def run_chained_attack(session_name):
    mode_label = "NON-AI SEQUENTIAL" if "Non_AI" in session_name else "AI HYBRID"
    print("\n" + "=" * 60)
    print(f"   CHAINED MULTI-ATTACK - {mode_label} VIDEO STEGANOGRAPHY")
    print("=" * 60)

    # Setup Paths dynamically
    session_dir = os.path.join(OUTPUT_DIR, session_name)
    video_in    = os.path.join(session_dir, "video_stego.avi")
    attack_dir  = os.path.join(session_dir, "attacked_videos")
    video_out   = os.path.join(attack_dir, "attack_extreme_chained.avi")

    # Cek video stego
    if not os.path.exists(video_in):
        print(f"[ERROR] Video stego tidak ditemukan: {video_in}")
        return False

    os.makedirs(attack_dir, exist_ok=True)
    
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

    print(f"\n[INFO] Menjalankan 5 Serangan Sekaligus pada setiap frame...")
    print(f"       1. JPEG Compression (Q=80)")
    print(f"       2. Gaussian Noise (std=10)")
    print(f"       3. Resize Scale (0.75)")
    print(f"       4. Gaussian Blur (k=3)")
    print(f"       5. Brightness Shift (delta=-10)\n")

    for _ in tqdm(range(total_f), desc="Chained Attack", unit="f"):
        ret, frame = cap.read()
        if not ret:
            break

        # Terapkan serangan bertubi-tubi
        f_attacked = apply_jpeg(frame, 80)
        f_attacked = apply_gaussian_noise(f_attacked, 10)
        f_attacked = apply_resize(f_attacked, 0.75)
        f_attacked = apply_blur(f_attacked, 3)
        f_attacked = apply_brightness(f_attacked, -10)

        writer.write(f_attacked)

    cap.release()
    writer.release()
    
    size_mb = os.path.getsize(video_out) / (1024 * 1024)
    print("\n" + "=" * 60)
    print("[SELESAI] Chained Attack Selesai!")
    print(f"  -> Output: attack_extreme_chained.avi ({size_mb:.1f} MB)")
    print(f"  -> Tersimpan di: {attack_dir}")
    print("=" * 60)
    return True

if __name__ == "__main__":
    # Test script directly if needed
    run_chained_attack("Testing_Web_1")
