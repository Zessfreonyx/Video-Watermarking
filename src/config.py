import os

# ==============================================================================
# CONFIG.PY - PUSAT KONFIGURASI PROYEK TA
# AI-Based Adaptive Video Steganography (Hybrid SS + QIM)
#
# PENTING: Semua nilai di sini harus KONSISTEN di seluruh script!
# Jika ingin mengubah parameter, cukup ubah di file ini saja.
# ==============================================================================

# --- PATH FOLDER UTAMA ---
BASE_DIR       = r"F:\TELKOM\Semester 8\TA FINAL"
DATA_DIR       = os.path.join(BASE_DIR, "data")
MODEL_DIR      = os.path.join(BASE_DIR, "models")
ASSETS_DIR     = os.path.join(BASE_DIR, "assets")
OUTPUT_DIR     = os.path.join(BASE_DIR, "output")

# --- PATH FILE SPESIFIK ---
BOSSBASE_PATH  = os.path.join(DATA_DIR, "BOSSbase_1.01")
OUTPUT_CSV     = os.path.join(DATA_DIR, "dataset_stego.csv")

# --- PATH MULTI-MODEL ---
# Dictionary: nama model -> path file .pkl
MODEL_PATHS = {
    "Gradient Boosting" : os.path.join(MODEL_DIR, "model_gradboost.pkl"),
    "Random Forest"     : os.path.join(MODEL_DIR, "model_rf.pkl"),
    "SVM"               : os.path.join(MODEL_DIR, "model_svm.pkl"),
    "Decision Tree"     : os.path.join(MODEL_DIR, "model_dt.pkl"),
}

# Dictionary: nama model -> folder laporan training
REPORT_DIRS = {
    "Gradient Boosting" : os.path.join(MODEL_DIR, "training_report_gradboost"),
    "Random Forest"     : os.path.join(MODEL_DIR, "training_report_rf"),
    "SVM"               : os.path.join(MODEL_DIR, "training_report_svm"),
    "Decision Tree"     : os.path.join(MODEL_DIR, "training_report_dt"),
}

# Alias backward-compatible (dipakai oleh script lama sebelum multi-model)
MODEL_PATH  = MODEL_PATHS["Gradient Boosting"]
REPORT_DIR  = REPORT_DIRS["Gradient Boosting"]

# ==============================================================================
# PARAMETER HYBRID EMBEDDING
# WAJIB sama di: Labeling (Script 1), Encoder (Script 3), Decoder (Script 5)
# ==============================================================================
BLOCK_SIZE     = 8      # Ukuran blok DCT (8x8 piksel)
ALPHA_SS       = 20     # Kekuatan Spread Spectrum
DELTA_QIM      = 30     # Step size Quantization Index Modulation
SECRET_KEY     = 999    # Kunci PN-Sequence (rahasia, harus sama Encoder & Decoder)

# ==============================================================================
# KONFIGURASI WATERMARK
# WAJIB sama di: Encoder (Script 3), Decoder (Script 5), Aplikasi
# ==============================================================================
WATERMARK_SIZE = (64, 64)   # Ukuran logo user akan di-resize ke ini (64x64 = 4.096 bit)

# ==============================================================================
# KONFIGURASI VIDEO
# ==============================================================================
TARGET_FPS          = 30            # Standar FPS setelah konversi
FRAMES_PER_SEC      = 5             # Jumlah frame "juara" yang disisipi per detik
MIN_RESOLUTION      = (640, 360)    # Resolusi minimal yang diterima (360p)
MAX_RESOLUTION      = (1920, 1080)  # Resolusi maksimal yang diterima (1080p)
MIN_DURATION_SEC    = 3             # Durasi video minimal (detik)
MAX_DURATION_SEC    = 300           # Durasi video maksimal (5 menit)
OUTPUT_FOURCC       = "MJPG"        # Format codec output (lossless-like)
OUTPUT_EXTENSION    = ".avi"        # Ekstensi file output video

# ==============================================================================
# KONFIGURASI DATASET LABELING (Script 1)
# ==============================================================================
NUM_IMAGES          = 500
BLOCKS_PER_IMG      = 200
RANDOM_SEED         = 42

# ==============================================================================
# PARAMETER MULTI-ATTACK SIMULATION (Script 1 & Script 4)
# ==============================================================================
ATTACK_JPEG_LEVELS  = [90, 70, 50]
ATTACK_NOISE_STD    = 8
ATTACK_RESIZE_SCALE = 0.5
BER_THRESHOLD       = 0.0

# ==============================================================================
# HYPERPARAMETER GRADIENT BOOSTING (Script 2)
# ==============================================================================
GB_PARAMS = {
    "n_estimators"      : 300,
    "learning_rate"     : 0.05,
    "max_depth"         : 5,
    "min_samples_split" : 20,
    "min_samples_leaf"  : 10,
    "subsample"         : 0.8,
    "max_features"      : "sqrt",
    "random_state"      : 42,
    "verbose"           : 1
}
TEST_SIZE  = 0.2
CV_FOLDS   = 5

# ==============================================================================
# HYPERPARAMETER RANDOM FOREST (Script 2)
# ==============================================================================
RF_PARAMS = {
    "n_estimators"      : 300,
    "max_depth"         : 10,
    "min_samples_split" : 10,
    "min_samples_leaf"  : 5,
    "max_features"      : "sqrt",
    "random_state"      : 42,
    "n_jobs"            : -1,
    "verbose"           : 1
}

# ==============================================================================
# HYPERPARAMETER SVM (Script 2)
# CATATAN: SVM lambat untuk dataset besar. Gunakan subset data jika perlu.
# ==============================================================================
SVM_PARAMS = {
    "kernel"        : "rbf",    # RBF kernel cocok untuk data non-linear
    "C"             : 1.0,      # Regularisasi: lebih besar = lebih fit ke training
    "gamma"         : "scale",  # Otomatis scale berdasarkan jumlah fitur
    "random_state"  : 42,
    "probability"   : False
}
SVM_MAX_ROWS = 30000  # Batasi jumlah baris untuk training SVM agar tidak terlalu lambat

# ==============================================================================
# HYPERPARAMETER DECISION TREE (Script 2)
# ==============================================================================
DT_PARAMS = {
    "max_depth"         : 10,
    "min_samples_split" : 20,
    "min_samples_leaf"  : 10,
    "max_features"      : "sqrt",
    "random_state"      : 42
}
