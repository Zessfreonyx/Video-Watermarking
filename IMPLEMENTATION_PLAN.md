# ⚡ PROJECT IMPLEMENTATION PLAN & FEATURE TRACKER
> **Tugas Akhir:** AI-Based Adaptive Video Steganography using Hybrid Embedding (SS + QIM) & Gradient Boosting

Dokumen ini adalah papan pelacak dinamis (*living tracking board*) untuk mendokumentasikan setiap rencana pengembangan dan penambahan fitur baru pada proyek Tugas Akhir Anda secara profesional.

---

## 📅 PAPAN DETEKSI & STATUS FITUR

| No | Tanggal & Waktu Rencana | Nama Fitur / Tugas | File Target | Status Pengerjaan | Tanggal Realisasi | Keterangan |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **1** | 20 Mei 2026, 18:30 WIB | **Simulasi Serangan Bertubi-tubi (Chained Attack)** | `src/4b_chained_attack.py` | ![Status: Selesai](https://img.shields.io/badge/STATUS-SUKSES_TERUJI-green?style=flat-square&logo=checkmarx) | 21 Mei 2026 | Membuat modul mandiri untuk merantai 5 jenis serangan sekaligus. |
| **2** | 20 Mei 2026, 18:30 WIB | **Integrasi Opsi Chained Attack di Web UI** | `testing_kit.py` | ![Status: Selesai](https://img.shields.io/badge/STATUS-SUKSES_TERUJI-green?style=flat-square&logo=checkmarx) | 21 Mei 2026 | Menambahkan tombol pemicu baru pada Tab Simulator Streamlit. |

> [!IMPORTANT]
> **Petunjuk Pelacakan:**
> *   Status pengerjaan menggunakan **Shields.io Badges** dinamis agar progres terlihat premium.
> *   Begitu pengerjaan dimulai, status akan diubah ke ![Status: Sedang Dikerjakan](https://img.shields.io/badge/STATUS-PROSES_CODING-blue?style=flat-square&logo=visualstudiocode).
> *   Setelah selesai dan teruji, status diubah ke ![Status: Selesai](https://img.shields.io/badge/STATUS-SUKSES_TERUJI-green?style=flat-square&logo=checkmarx).

---

## ⚔️ ALUR SERANGAN EKSTREM (CHAINED MULTI-ATTACK)

Berikut adalah visualisasi alur bagaimana setiap frame video stego asli diproses secara bertubi-tubi hingga menghasilkan video rusak yang terkompresi secara akumulatif:

```mermaid
flowchart TD
    %% Styling Node Utama
    classDef inputClass fill:#2E86C1,stroke:#1B4F72,stroke-width:2px,color:#fff;
    classDef attackClass fill:#D35400,stroke:#7E5109,stroke-width:2px,color:#fff;
    classDef outputClass fill:#27AE60,stroke:#196F3D,stroke-width:2px,color:#fff;

    A["🎥 Video Stego Asli (.avi)"]:::inputClass
    
    subgraph Pipeline_Serangan ["🔥 Rantai Proses Per Frame (Chained)"]
        B["1️⃣ JPEG Compression<br>(Quality = 80)"]:::attackClass
        C["2️⃣ Gaussian Noise<br>(std = 10)"]:::attackClass
        D["3️⃣ Resize Down & Up<br>(Scale = 0.75)"]:::attackClass
        E["4️⃣ Gaussian Blur<br>(Kernel Size = 3)"]:::attackClass
        F["5️⃣ Brightness Shift<br>(Delta = -10)"]:::attackClass
    end
    
    G["💥 Video Extreme Attacked<br>('attack_extreme_chained.avi')"]:::outputClass

    %% Aliran Data
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

---

## 🛠️ RENCANA SPESIFIKASI TEKNIS

### 1. Pembuatan File Baru: `src/4b_chained_attack.py`
Skrip mandiri (*standalone*) yang berisikan fungsi pengubah frame terisolasi.
*   **Fungsi Utama**: `run_chained_attack(session_name)`
*   **Keamanan Kode**: Menyalin fungsi matematika `apply_jpeg`, `apply_gaussian_noise`, `apply_resize`, `apply_blur`, dan `apply_brightness` agar mandiri dari ketergantungan modul eksternal yang rentan patah.

### 2. Modifikasi File: `testing_kit.py`
Menghubungkan file pengujian ekstrem ke Streamlit.
*   **Penyisipan**:
    ```python
    # Sekitar baris 18
    extreme_attack = importlib.import_module("4b_chained_attack")
    ```
*   **Tombol di Tab 3**:
    ```python
    st.markdown("---")
    st.subheader("🔥 Pengujian Batas Ekstrem (Chained Attack)")
    if st.button("💣 Jalankan Serangan Bertubi-tubi (Chained)"):
        # Logika pemanggilan fungsi run_chained_attack
    ```

---

## 📊 DAFTAR CENTANG VERIFIKASI AKHIR (*READY FOR TRIAL*)

- [x] Skrip `4b_chained_attack.py` terbuat dan berjalan lancar tanpa syntax error.
- [x] Tombol pengujian chained berhasil muncul di Tab 3 web UI Streamlit.
- [x] File output `attack_extreme_chained.avi` sukses dibuat dan terisi frame yang terdistorsi secara akumulatif.
- [x] Modul Decoder di Tab 4 berhasil mengekstrak logo dari video rusak tersebut secara dinamis.
- [x] Modul Benchmarking berhasil menghitung & menampilkan data nilai PSNR, SSIM, BER, dan NC khusus untuk baris serangan berantai tersebut.
