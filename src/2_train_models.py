import pandas as pd
import numpy as np
import joblib
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from config import (
    MODEL_PATHS, REPORT_DIRS, MODEL_DIR,
    GB_PARAMS, RF_PARAMS, SVM_PARAMS, DT_PARAMS,
    SVM_MAX_ROWS, TEST_SIZE, CV_FOLDS
)

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI
# ==============================================================================
INPUT_CSV    = r"F:\TELKOM\Semester 8\TA FINAL\data\dataset_stegoV2.csv"
FEATURE_COLS = ["Entropy", "Variance", "Mean", "Edge_Density", "DCT_Energy"]
LABEL_COL    = "Label"
RANDOM_SEED  = 42

# Daftar semua model yang akan dilatih
# Format: (nama_model, kelas_model, params, butuh_scaler)
# SVM butuh StandardScaler karena sensitif terhadap skala fitur
MODEL_DEFINITIONS = [
    ("Gradient Boosting", GradientBoostingClassifier, GB_PARAMS,  False),
    ("Random Forest",     RandomForestClassifier,     RF_PARAMS,  False),
    ("Decision Tree",     DecisionTreeClassifier,     DT_PARAMS,  False),
    ("SVM",               SVC,                        SVM_PARAMS, True),
]


# ==============================================================================
# BAGIAN 1: LOAD & VALIDASI DATA
# ==============================================================================
def load_and_validate_data(csv_path):
    """Membaca CSV, validasi kolom, dan tampilkan info awal."""
    print(f"[DATA] Membaca dataset dari: {csv_path}")
    if not os.path.exists(csv_path):
        print(f"[ERROR] File CSV tidak ditemukan!")
        print(f"        Jalankan dulu script 1_dataset_labeling.py")
        exit()

    df = pd.read_csv(csv_path)

    required_cols = FEATURE_COLS + [LABEL_COL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[ERROR] Kolom berikut tidak ditemukan di CSV: {missing}")
        exit()

    print(f"    -> Total baris          : {len(df):,}")
    print(f"    -> Total fitur          : {len(FEATURE_COLS)}")
    print(f"    -> Label 1 (Robust)     : {df[LABEL_COL].sum():,} ({df[LABEL_COL].mean()*100:.1f}%)")
    print(f"    -> Label 0 (Tdk Robust) : {(df[LABEL_COL]==0).sum():,} ({(1-df[LABEL_COL].mean())*100:.1f}%)")
    return df


# ==============================================================================
# BAGIAN 2: SMOTE BALANCING
# ==============================================================================
def check_and_balance(X, y):
    """Jika salah satu kelas < 35%, lakukan SMOTE."""
    ratio = y.mean()
    print(f"\n[BALANCE] Cek Keseimbangan Data...")
    print(f"    -> Rasio Label 1 : {ratio*100:.1f}%")

    if ratio < 0.35 or ratio > 0.65:
        print(f"    -> [WARNING] Data tidak seimbang! Melakukan SMOTE balancing...")
        smote = SMOTE(random_state=RANDOM_SEED)
        X_bal, y_bal = smote.fit_resample(X, y)
        print(f"    -> Setelah SMOTE : {y_bal.sum():,} Label-1 | {(y_bal==0).sum():,} Label-0")
        return X_bal, y_bal
    else:
        print(f"    -> Data sudah seimbang. SMOTE tidak diperlukan.")
        return X, y


# ==============================================================================
# BAGIAN 3: SIMPAN LAPORAN (Report Per Model)
# ==============================================================================
def save_reports(model_name, model, cm, cv_scores, feature_names,
                 acc, prec, rec, f1, report_dir, params, has_feature_importance):
    """Simpan grafik confusion matrix, feature importance (jika ada), dan summary teks."""
    os.makedirs(report_dir, exist_ok=True)

    # --- Plot 1: Confusion Matrix ---
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Pred: Tidak Robust", "Pred: Robust"],
                yticklabels=["Asli: Tidak Robust", "Asli: Robust"])
    plt.title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    cm_path = os.path.join(report_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"    -> Confusion Matrix     : {cm_path}")

    # --- Plot 2: Feature Importance (Gradient Boosting, Random Forest, Decision Tree) ---
    fi_path = os.path.join(report_dir, "feature_importance.png")
    if has_feature_importance:
        importances = model.feature_importances_
        sorted_idx  = np.argsort(importances)[::-1]
        plt.figure(figsize=(8, 5))
        plt.bar(range(len(feature_names)), importances[sorted_idx], color="steelblue")
        plt.xticks(range(len(feature_names)), [feature_names[i] for i in sorted_idx], rotation=15)
        plt.title(f"Feature Importance — {model_name}")
        plt.ylabel("Importance Score")
        plt.tight_layout()
        plt.savefig(fi_path, dpi=150)
        plt.close()
        print(f"    -> Feature Importance   : {fi_path}")
    else:
        # SVM tidak punya feature_importances_ → simpan gambar placeholder
        plt.figure(figsize=(8, 5))
        plt.text(0.5, 0.5, "Feature Importance\ntidak tersedia untuk SVM\n(kernel = RBF non-linear)",
                 ha='center', va='center', fontsize=14, color='gray',
                 transform=plt.gca().transAxes)
        plt.title(f"Feature Importance — {model_name}")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(fi_path, dpi=150)
        plt.close()
        print(f"    -> Feature Importance   : (tidak tersedia untuk SVM) {fi_path}")

    # --- Plot 3: Cross Validation Score per Fold ---
    cv_path = os.path.join(report_dir, "cv_scores.png")
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(cv_scores)+1), cv_scores * 100, marker='o',
             color='green', linewidth=2)
    plt.axhline(y=cv_scores.mean() * 100, color='red', linestyle='--',
                label=f'Mean: {cv_scores.mean()*100:.1f}%')
    plt.title(f"Cross Validation F1-Score per Fold — {model_name}")
    plt.xlabel("Fold ke-")
    plt.ylabel("F1-Score (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(cv_path, dpi=150)
    plt.close()
    print(f"    -> CV Score Plot        : {cv_path}")

    # --- Simpan Ringkasan Teks ---
    summary_path = os.path.join(report_dir, "training_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"=== TRAINING SUMMARY - {model_name.upper()} ===\n\n")
        f.write(f"Model       : {model_name}\n")
        for k, v in params.items():
            f.write(f"{k:<20}: {v}\n")
        f.write(f"\nAkurasi     : {acc*100:.2f}%\n")
        f.write(f"Presisi     : {prec*100:.2f}%\n")
        f.write(f"Recall      : {rec*100:.2f}%\n")
        f.write(f"F1-Score    : {f1*100:.2f}%\n\n")
        f.write(f"CV F1 Mean  : {cv_scores.mean()*100:.2f}%\n")
        f.write(f"CV F1 Std   : ±{cv_scores.std()*100:.2f}%\n\n")
        if has_feature_importance:
            f.write("Feature Importances:\n")
            importances = model.feature_importances_
            for i in np.argsort(importances)[::-1]:
                f.write(f"  {feature_names[i]:<15}: {importances[i]:.4f}\n")
        else:
            f.write("Feature Importance: Tidak tersedia (SVM kernel RBF)\n")
    print(f"    -> Training Summary     : {summary_path}")


# ==============================================================================
# BAGIAN 4: TRAIN SATU MODEL
# ==============================================================================
def train_one_model(model_name, model_class, params, butuh_scaler,
                    X_train, X_test, y_train, y_test, X_full, y_full):
    """Melatih satu model, mengevaluasi, cross-validate, lalu simpan laporan & .pkl."""

    print(f"\n{'='*65}")
    print(f"   TRAINING: {model_name.upper()}")
    print(f"{'='*65}")

    report_dir  = REPORT_DIRS[model_name]
    model_path  = MODEL_PATHS[model_name]
    scaler      = None

    # SVM: pakai subset data & scale fitur
    X_tr = X_train.copy()
    X_te = X_test.copy()
    X_fl = X_full.copy()

    if butuh_scaler:
        print(f"    [INFO] SVM: Menggunakan StandardScaler + subset {SVM_MAX_ROWS:,} baris")
        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr)
        X_te   = scaler.transform(X_te)
        X_fl   = scaler.transform(X_fl)

        # Batasi data training SVM agar tidak terlalu lambat
        if len(X_tr) > SVM_MAX_ROWS:
            idx  = np.random.choice(len(X_tr), SVM_MAX_ROWS, replace=False)
            X_tr = X_tr[idx]
            y_train_svm = y_train[idx]
        else:
            y_train_svm = y_train

        model = model_class(**params)
        print(f"    [TRAIN] Melatih model (ini mungkin lambat)...")
        model.fit(X_tr, y_train_svm)
    else:
        model = model_class(**params)
        print(f"    [TRAIN] Melatih model...")
        model.fit(X_tr, y_train)

    # Evaluasi
    y_pred = model.predict(X_te)
    acc    = accuracy_score(y_test, y_pred)
    prec   = precision_score(y_test, y_pred, zero_division=0)
    rec    = recall_score(y_test, y_pred, zero_division=0)
    f1     = f1_score(y_test, y_pred, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n    {'='*40}")
    print(f"    HASIL EVALUASI — {model_name}")
    print(f"    {'='*40}")
    print(f"    Accuracy  : {acc*100:.2f}%")
    print(f"    Precision : {prec*100:.2f}%")
    print(f"    Recall    : {rec*100:.2f}%")
    print(f"    F1-Score  : {f1*100:.2f}%")
    print(f"    {'='*40}")

    # Cross Validation (5-fold)
    print(f"\n    [CV] Cross Validation ({CV_FOLDS}-Fold)...")
    cv_obj = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # Untuk SVM gunakan subset + scaler di CV
    if butuh_scaler:
        if len(X_fl) > SVM_MAX_ROWS:
            idx_cv = np.random.choice(len(X_fl), SVM_MAX_ROWS, replace=False)
            X_cv   = X_fl[idx_cv]
            y_cv   = y_full[idx_cv]
        else:
            X_cv, y_cv = X_fl, y_full
        cv_scores = cross_val_score(model_class(**params), X_cv, y_cv,
                                    cv=cv_obj, scoring="f1", n_jobs=-1)
    else:
        cv_scores = cross_val_score(model, X_fl, y_full,
                                    cv=cv_obj, scoring="f1", n_jobs=-1)

    print(f"    -> F1 tiap fold : {[f'{s*100:.1f}%' for s in cv_scores]}")
    print(f"    -> F1 Rata-rata : {cv_scores.mean()*100:.2f}%")
    print(f"    -> Standar Dev  : ±{cv_scores.std()*100:.2f}%")
    if cv_scores.std() > 0.05:
        print(f"    -> [WARNING] Std tinggi, model mungkin sedikit overfitting!")
    else:
        print(f"    -> [OK] Model stabil dan general.")

    # Simpan model .pkl
    os.makedirs(MODEL_DIR, exist_ok=True)
    if scaler:
        # Simpan model bersama scaler dalam satu dict agar bisa dipakai encoder
        joblib.dump({"model": model, "scaler": scaler}, model_path)
        print(f"\n    -> Model + Scaler disimpan : {model_path}")
    else:
        joblib.dump(model, model_path)
        print(f"\n    -> Model disimpan          : {model_path}")

    # Simpan laporan
    print(f"    [LAPORAN] Menyimpan Laporan Visual...")
    has_fi = hasattr(model, "feature_importances_")
    save_reports(model_name, model, cm, cv_scores, FEATURE_COLS,
                 acc, prec, rec, f1, report_dir, params, has_fi)

    return acc, prec, rec, f1, cv_scores.mean()


# ==============================================================================
# FUNGSI UTAMA: TRAIN SEMUA MODEL
# ==============================================================================
def run_semua_training(model_names=None):
    """
    Fungsi utama yang bisa dipanggil dari terminal maupun Streamlit.
    Jika model_names diisi (misal: ["Random Forest"]), hanya model itu yang dilatih.
    Jika None, semua model akan dilatih.
    """
    print("\n" + "=" * 65)
    print("   MULTI-MODEL TRAINING - AI HYBRID VIDEO STEGANOGRAPHY")
    print("   Model: Gradient Boosting | Random Forest | SVM | Decision Tree")
    print("=" * 65)

    # 1. Load Data (hanya satu kali)
    df = load_and_validate_data(INPUT_CSV)
    X  = df[FEATURE_COLS].values
    y  = df[LABEL_COL].values

    # 2. SMOTE balancing
    X, y = check_and_balance(X, y)

    # 3. Split data (hanya satu kali, digunakan semua model)
    print(f"\n[SPLIT] Membagi Data (Train {int((1-TEST_SIZE)*100)}% | Test {int(TEST_SIZE*100)}%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"    -> Data Training : {len(X_train):,} sampel")
    print(f"    -> Data Testing  : {len(X_test):,} sampel")

    # 4. Filter model yang akan dilatih
    to_train = MODEL_DEFINITIONS
    if model_names is not None:
        to_train = [(n, c, p, s) for n, c, p, s in MODEL_DEFINITIONS if n in model_names]

    # 5. Latih semua model satu per satu
    summary_results = []
    for model_name, model_class, params, butuh_scaler in to_train:
        acc, prec, rec, f1, cv_f1 = train_one_model(
            model_name, model_class, params, butuh_scaler,
            X_train, X_test, y_train, y_test, X, y
        )
        summary_results.append((model_name, acc, prec, rec, f1, cv_f1))

    # 6. Ringkasan perbandingan semua model
    print(f"\n\n{'='*65}")
    print(f"   RINGKASAN PERBANDINGAN SEMUA MODEL")
    print(f"{'='*65}")
    print(f"{'Model':<22} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'CV-F1':>8}")
    print(f"{'-'*65}")
    best_model = max(summary_results, key=lambda x: x[4])  # Ranking by F1
    for name, acc, prec, rec, f1, cv_f1 in summary_results:
        mark = " ← TERBAIK" if name == best_model[0] else ""
        print(f"{name:<22} {acc*100:>7.2f}% {prec*100:>7.2f}% {rec*100:>7.2f}% "
              f"{f1*100:>7.2f}% {cv_f1*100:>7.2f}%{mark}")
    print(f"{'='*65}")
    print(f"\n[SELESAI] Semua model berhasil dilatih dan disimpan!")
    print(f"  -> Folder Model   : {MODEL_DIR}")
    print(f"  -> Jumlah Model   : {len(summary_results)} model (.pkl)")
    print(f"{'='*65}")
    return True


# ==============================================================================
# ENTRY POINT (Cara 1: via Terminal)
# ==============================================================================
if __name__ == "__main__":
    run_semua_training()
