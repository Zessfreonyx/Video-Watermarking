import pandas as pd
import numpy as np
import joblib
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI
# ==============================================================================
INPUT_CSV    = r"F:\TELKOM\Semester 8\TA FINAL\data\dataset_stegoV2.csv"
MODEL_DIR    = r"F:\TELKOM\Semester 8\TA FINAL\models"
MODEL_PATH   = os.path.join(MODEL_DIR, "model_gradboost.pkl")
REPORT_DIR   = os.path.join(MODEL_DIR, "training_report")

# Nama kolom fitur (harus sesuai dengan output CSV dari Script 1)
FEATURE_COLS = ["Entropy", "Variance", "Mean", "Edge_Density", "DCT_Energy"]
LABEL_COL    = "Label"

# --- Hyperparameter Gradient Boosting ---
# Disesuaikan untuk dataset tabular ~100.000 baris dengan 5 fitur
GB_PARAMS = {
    "n_estimators"      : 300,    # Jumlah pohon: lebih banyak = lebih akurat tapi lebih lambat
    "learning_rate"     : 0.05,   # Kecil = belajar pelan tapi lebih stabil (hindari overfitting)
    "max_depth"         : 5,      # Kedalaman pohon: 5 sudah cukup untuk 5 fitur
    "min_samples_split" : 20,     # Minimal sampel untuk split: cegah pohon terlalu detail
    "min_samples_leaf"  : 10,     # Minimal sampel di daun: cegah overfitting
    "subsample"         : 0.8,    # Pakai 80% data per pohon (Stochastic GB = lebih robust)
    "max_features"      : "sqrt", # Pakai subset fitur acak (mirip Random Forest, lebih general)
    "random_state"      : 42,     # Seed untuk reproduksibilitas
    "verbose"           : 1       # Tampilkan progress training
}

TEST_SIZE    = 0.2   # 80% training, 20% testing
RANDOM_SEED  = 42
CV_FOLDS     = 5     # K-Fold Cross Validation

# ==============================================================================
# FUNGSI PENDUKUNG
# ==============================================================================
def load_and_validate_data(csv_path):
    """Membaca CSV, validasi kolom, dan tampilkan info awal."""
    print(f"[1] Membaca dataset dari: {csv_path}")
    if not os.path.exists(csv_path):
        print(f"[ERROR] File CSV tidak ditemukan!")
        print(f"        Jalankan dulu script 1_dataset_labeling.py")
        exit()

    df = pd.read_csv(csv_path)

    # Validasi kolom
    required_cols = FEATURE_COLS + [LABEL_COL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"[ERROR] Kolom berikut tidak ditemukan di CSV: {missing}")
        exit()

    print(f"    -> Total baris    : {len(df):,}")
    print(f"    -> Total fitur    : {len(FEATURE_COLS)}")
    print(f"    -> Label 1 (Robust)      : {df[LABEL_COL].sum():,} ({df[LABEL_COL].mean()*100:.1f}%)")
    print(f"    -> Label 0 (Tidak Robust): {(df[LABEL_COL]==0).sum():,} ({(1-df[LABEL_COL].mean())*100:.1f}%)")

    return df


def check_and_balance(X, y):
    """
    Cek keseimbangan kelas.
    Jika salah satu kelas < 35%, lakukan SMOTE (oversampling kelas minoritas).
    """
    ratio = y.mean()
    print(f"\n[2] Cek Keseimbangan Data...")
    print(f"    -> Rasio Label 1 : {ratio*100:.1f}%")

    if ratio < 0.35 or ratio > 0.65:
        print(f"    -> [WARNING] Data tidak seimbang! Melakukan SMOTE balancing...")
        smote   = SMOTE(random_state=RANDOM_SEED)
        X_bal, y_bal = smote.fit_resample(X, y)
        print(f"    -> Setelah SMOTE : {y_bal.sum():,} Label-1 | {(y_bal==0).sum():,} Label-0")
        return X_bal, y_bal
    else:
        print(f"    -> Data sudah seimbang. SMOTE tidak diperlukan.")
        return X, y


def train_model(X_train, y_train):
    """Melatih model Gradient Boosting dengan hyperparameter yang sudah dikonfigurasi."""
    print(f"\n[4] Training Model Gradient Boosting...")
    print(f"    -> n_estimators  : {GB_PARAMS['n_estimators']}")
    print(f"    -> learning_rate : {GB_PARAMS['learning_rate']}")
    print(f"    -> max_depth     : {GB_PARAMS['max_depth']}")
    print(f"    -> subsample     : {GB_PARAMS['subsample']}")
    print()

    model = GradientBoostingClassifier(**GB_PARAMS)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, feature_names):
    """Evaluasi lengkap: akurasi, presisi, recall, F1, confusion matrix."""
    print(f"\n[5] Evaluasi Model...")
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"   HASIL EVALUASI MODEL")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print(f"{'='*50}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Tidak Robust (0)", "Robust (1)"]))

    return acc, prec, rec, f1, cm, y_pred


def cross_validate_model(model, X, y):
    """K-Fold Cross Validation untuk memastikan model tidak overfitting."""
    print(f"\n[6] Cross Validation ({CV_FOLDS}-Fold)...")
    cv     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1", n_jobs=-1)

    print(f"    -> F1 tiap fold  : {[f'{s*100:.1f}%' for s in scores]}")
    print(f"    -> F1 Rata-rata  : {scores.mean()*100:.2f}%")
    print(f"    -> Standar Dev   : ±{scores.std()*100:.2f}%")

    if scores.std() > 0.05:
        print(f"    -> [WARNING] Std tinggi, model mungkin sedikit overfitting!")
    else:
        print(f"    -> [OK] Model stabil dan general.")

    return scores


def save_reports(model, cm, scores, feature_names, acc, prec, rec, f1):
    """Simpan grafik confusion matrix dan feature importance."""
    os.makedirs(REPORT_DIR, exist_ok=True)

    # --- Plot 1: Confusion Matrix ---
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Pred: Tidak Robust", "Pred: Robust"],
                yticklabels=["Asli: Tidak Robust", "Asli: Robust"])
    plt.title("Confusion Matrix - Gradient Boosting")
    plt.tight_layout()
    cm_path = os.path.join(REPORT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n    -> Confusion Matrix disimpan : {cm_path}")

    # --- Plot 2: Feature Importance ---
    importances = model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(feature_names)), importances[sorted_idx], color="steelblue")
    plt.xticks(range(len(feature_names)), [feature_names[i] for i in sorted_idx], rotation=15)
    plt.title("Feature Importance - Gradient Boosting")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    fi_path = os.path.join(REPORT_DIR, "feature_importance.png")
    plt.savefig(fi_path, dpi=150)
    plt.close()
    print(f"    -> Feature Importance disimpan: {fi_path}")

    # --- Plot 3: Cross Validation Score per Fold ---
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(scores)+1), scores * 100, marker='o', color='green', linewidth=2)
    plt.axhline(y=scores.mean() * 100, color='red', linestyle='--', label=f'Mean: {scores.mean()*100:.1f}%')
    plt.title("Cross Validation F1-Score per Fold")
    plt.xlabel("Fold ke-")
    plt.ylabel("F1-Score (%)")
    plt.legend()
    plt.tight_layout()
    cv_path = os.path.join(REPORT_DIR, "cv_scores.png")
    plt.savefig(cv_path, dpi=150)
    plt.close()
    print(f"    -> CV Score Plot disimpan     : {cv_path}")

    # --- Simpan Ringkasan Teks ---
    summary_path = os.path.join(REPORT_DIR, "training_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=== TRAINING SUMMARY - GRADIENT BOOSTING ===\n\n")
        f.write(f"Model       : GradientBoostingClassifier\n")
        f.write(f"n_estimators: {GB_PARAMS['n_estimators']}\n")
        f.write(f"learning_rate: {GB_PARAMS['learning_rate']}\n")
        f.write(f"max_depth   : {GB_PARAMS['max_depth']}\n\n")
        f.write(f"Accuracy    : {acc*100:.2f}%\n")
        f.write(f"Precision   : {prec*100:.2f}%\n")
        f.write(f"Recall      : {rec*100:.2f}%\n")
        f.write(f"F1-Score    : {f1*100:.2f}%\n\n")
        f.write(f"CV F1 Mean  : {scores.mean()*100:.2f}%\n")
        f.write(f"CV F1 Std   : ±{scores.std()*100:.2f}%\n\n")
        f.write("Feature Importances:\n")
        for i in np.argsort(importances)[::-1]:
            f.write(f"  {feature_names[i]:<15}: {importances[i]:.4f}\n")
    print(f"    -> Training Summary disimpan  : {summary_path}")


# ==============================================================================
# MAIN PROGRAM
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("   TRAINING MODEL - AI HYBRID VIDEO STEGANOGRAPHY")
    print("   Model: Gradient Boosting Classifier")
    print("=" * 60)

    # 1. Load & Validasi Data
    df = load_and_validate_data(INPUT_CSV)
    X  = df[FEATURE_COLS].values
    y  = df[LABEL_COL].values

    # 2. Cek & Balance Data (SMOTE jika perlu)
    X, y = check_and_balance(X, y)

    # 3. Split Data: 80% Train, 20% Test (Stratified agar proporsi label terjaga)
    print(f"\n[3] Membagi Data (Train 80% | Test 20%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"    -> Data Training : {len(X_train):,} sampel")
    print(f"    -> Data Testing  : {len(X_test):,} sampel")

    # 4. Training Model
    model = train_model(X_train, y_train)

    # 5. Evaluasi
    acc, prec, rec, f1, cm, y_pred = evaluate_model(model, X_test, y_test, FEATURE_COLS)

    # 6. Cross Validation
    scores = cross_validate_model(model, X, y)

    # 7. Simpan Model (.pkl)
    print(f"\n[7] Menyimpan Model...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"    -> Model disimpan di: {MODEL_PATH}")

    # 8. Simpan Laporan Visual
    print(f"\n[8] Menyimpan Laporan Visual...")
    save_reports(model, cm, scores, FEATURE_COLS, acc, prec, rec, f1)

    print("\n" + "=" * 60)
    print("[SELESAI] Training selesai! Model siap digunakan.")
    print(f"  -> Model PKL : {MODEL_PATH}")
    print(f"  -> Laporan   : {REPORT_DIR}")
    print("=" * 60)
