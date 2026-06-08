# TA FINAL: AI-Based Adaptive Video Steganography

## Arsitektur Folder:
- `src/`: Berisi semua source code Python utama (dinomori berdasarkan urutan kerja).
- `data/`: Untuk menyimpan dataset dari BOSSbase dan file CSV hasil ekstraksi fitur.
- `models/`: Untuk menyimpan file `.pkl` (model Gradient Boosting yang sudah ditraining).
- `assets/`: Menyimpan video asli, logo asli, dan bahan lainnya.
- `output/`: Menyimpan video stego hasil penyisipan, video yang diserang, dan logo hasil ekstraksi.

---

### 🚀 Cara Menjalankan Aplikasi (Streamlit)

Aplikasi pengujian (Testing Kit) untuk project ini dibangun menggunakan **Streamlit**. Ikuti langkah-langkah di bawah ini untuk menjalankannya di komputer lokal:

**1. Clone Repository**
Pastikan kamu sudah mengunduh project ini ke lokal:
```bash
git clone https://github.com/Zessfreonyx/Video-Watermarking.git
cd Video-Watermarking
```

**2. Buat Virtual Environment (Opsional tapi Direkomendasikan)**
```bash
python -m venv venv
# Untuk Windows:
venv\Scripts\activate
# Untuk Mac/Linux:
source venv/bin/activate
```

**3. Install Dependencies**
Install semua library yang dibutuhkan:
```bash
pip install streamlit opencv-python pandas scikit-learn numpy scipy xgboost
```
*(Sesuaikan jika ada library tambahan)*

**4. Jalankan Streamlit**
Jalankan file utama UI menggunakan perintah berikut:
```bash
streamlit run testing_kit.py
```

**5. Akses Aplikasi**
Setelah perintah dijalankan, terminal akan memunculkan URL lokal. Buka browser dan akses:
`http://localhost:8501`
