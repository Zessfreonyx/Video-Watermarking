# Panduan Lengkap & Penjelasan Detail Tugas Akhir (TA)
## Judul: AI-Based Adaptive Video Steganography using Hybrid Embedding (SS + QIM) & Gradient Boosting

Dokumen ini disusun sebagai panduan komprehensif bagi Anda untuk memahami setiap baris kode, konsep matematika, algoritma, serta alasan fisis di balik keputusan desain pada project Tugas Akhir (TA) ini. Panduan ini sangat berguna untuk menulis laporan akhir, menyusun slide presentasi, dan menghadapi pertanyaan dosen penguji saat sidang.

---

## 1. Konsep Dasar & Inovasi TA

Secara mendasar, steganografi bertujuan untuk menyisipkan informasi rahasia (dalam hal ini logo biner hitam-putih ukuran 64x64 piksel / 4.096 bit) ke dalam video digital pembawa (*cover video*) tanpa merusak kualitas visual video (*Imperceptibility*) dan tahan terhadap berbagai manipulasi (*Robustness*).

### Masalah Utama Steganografi Video Tradisional:
1. **Blind Embedding (Penyisipan Buta):** Metode tradisional menyisipkan data pada sembarang blok/piksel secara berurutan. Jika area yang disisipi adalah area datar (seperti langit biru atau dinding polos), maka perubahan piksel akan sangat terlihat oleh mata manusia (timbul efek *noise* atau bintik-bintik).
2. **Kerapuhan Kompresi:** Aplikasi sosial media (WhatsApp, Instagram, Telegram) atau platform video (YouTube) selalu melakukan kompresi video secara agresif saat diunggah. Kompresi ini biasanya akan menghapus detail-detail kecil visual (frekuensi tinggi), sehingga watermark steganografi tradisional akan langsung hancur.

### Solusi & Inovasi pada Project TA Anda:
1. **Seleksi Adaptif Berbasis AI:** Menggunakan model machine learning (**Gradient Boosting**) sebagai pengambil keputusan cerdas (*Frame Selector*) yang bertugas memilih frame mana saja yang paling kokoh untuk ditumpangi data berdasarkan ciri-ciri statistik fisiknya.
2. **Domain Frekuensi (DCT):** Penyisipan tidak dilakukan langsung pada warna piksel (domain spasial LSB), melainkan memindahkan sinyal citra ke domain frekuensi menggunakan **DCT (Discrete Cosine Transform)** pada blok 8x8 piksel.
3. **Metode Hybrid (SS + QIM):** Menggabungkan dua kekuatan metode steganografi terkuat secara bersamaan dalam satu blok DCT demi ketahanan (*robustness*) sekaligus kapasitas yang optimal.
4. **Strategi Redundansi & Majority Voting:** Menyisipkan satu logo penuh ke setiap frame juara yang terpilih secara berulang-ulang, lalu menggunakan sistem pemungutan suara terbanyak (*majority voting*) saat proses pembacaan (*decoding*) untuk mereduksi *error rate* (BER) mendekati 0%.

---

## 2. Bedah Detail Istilah Teknis & Teori Dasar (Wajib Dikuasai untuk Sidang)

Di bawah ini adalah penjelasan mendalam mengenai parameter, operator filter, dan konsep matematis yang digunakan dalam project Anda dengan format rumus yang mudah dibaca langsung di editor teks:

### A. DCT (Discrete Cosine Transform) - 8x8 Piksel
> [!NOTE]
> **DCT** adalah fungsi matematika yang digunakan untuk mengubah representasi blok gambar dari **domain spasial** (nilai kecerahan piksel dari 0-255) ke dalam **domain frekuensi** (nilai kosinus frekuensi rendah ke tinggi).

*   **Bagaimana cara kerjanya?** Blok gambar berukuran 8x8 piksel dimasukkan ke dalam rumus DCT dan menghasilkan matriks koefisien 8x8 baru. 
    *   **Kiri Atas (DC Coefficient):** Berisi nilai rata-rata tingkat kecerahan blok (memiliki energi terbesar).
    *   **Kanan Bawah (AC Coefficients Frekuensi Tinggi):** Merepresentasikan perubahan detail visual yang sangat tajam dan halus.
*   **Mengapa digunakan pada TA ini?** Standar kompresi video (H.264/MPEG) bekerja dengan membuang frekuensi tinggi (kanan bawah) karena mata manusia tidak sensitif terhadap area tersebut. Dengan melakukan transformasi DCT, kita bisa dengan sengaja **menghindari frekuensi tinggi** dan menyisipkan data pada **frekuensi rendah dan menengah** yang pasti aman dan dipertahankan saat video dikompres oleh sistem.

---

### B. Filter Sobel & Edge Density (Kerapatan Tepi)
> [!NOTE]
> **Filter Sobel** adalah operator diferensial/turunan pertama yang digunakan dalam pengolahan citra digital untuk mendeteksi tepi (*edge detection*) secara horizontal dan vertikal.

*   **Bagaimana cara kerjanya?** Menggunakan dua matriks kernel 3x3 untuk melakukan konvolusi pada gambar:
    *   **Kernel Horizontal (Gx):** Digunakan untuk mendeteksi tepi arah vertikal (perubahan warna arah kiri-kanan).
        ```text
             [ -1   0   1 ]
        Gx = [ -2   0   2 ]
             [ -1   0   1 ]
        ```
    *   **Kernel Vertikal (Gy):** Digunakan untuk mendeteksi tepi arah horizontal (perubahan warna arah atas-bawah).
        ```text
             [ -1  -2  -1 ]
        Gy = [  0   0   0 ]
             [  1   2   1 ]
        ```
    *   **Gradien Magnitudo Total (G):**
        ```text
        G = akar_kuadrat( Gx² + Gy² )
        ```
        Kombinasi nilai horizontal dan vertikal ini digunakan untuk mendeteksi seberapa tajam tepi visual pada piksel tersebut.
*   **Mengapa digunakan pada TA ini?** Untuk mengukur **Edge Density** (kerapatan tepi) pada blok 8x8. Secara psikofisik manusia, ada fenomena yang disebut **Visual Masking**. Mata kita sangat toleran terhadap distorsi atau noise jika noise tersebut diletakkan di dekat garis tepi yang tajam atau area bertekstur kasar. Jadi, menyisipkan data pada blok yang memiliki *edge density* tinggi akan membuat watermark menjadi sangat tidak terlihat (*imperceptible*).

---

### C. Shannon Entropy (Entropi Shannon)
> [!NOTE]
> **Entropi Shannon** adalah ukuran statistik untuk menghitung tingkat keacakan, ketidakpastian, atau kerapatan informasi tekstur dalam sebuah blok citra.

*   **Bagaimana cara kerjanya?** Dihitung berdasarkan probabilitas munculnya setiap nilai intensitas warna dalam blok. Blok yang datar (homogen, misal: langit) memiliki entropi mendekati 0. Blok yang memiliki tekstur sangat kaya, acak, dan kompleks (misal: rumput, daun, rambut) memiliki entropi mendekati batas maksimum.
*   **Mengapa digunakan pada TA ini?** Sebagai salah satu indikator terbaik untuk mencari tekstur kompleks. Semakin tinggi nilai entropi suatu blok, semakin acak perilakunya, sehingga semakin aman pula area tersebut ditumpangi oleh bit watermark rahasia tanpa dicurigai.

---

### D. Variance (Variansi)
> [!NOTE]
> **Variance** mengukur seberapa jauh penyebaran nilai intensitas warna piksel dari nilai rata-ratanya di dalam satu blok 8x8.

*   **Mengapa digunakan pada TA ini?** Variansi mencerminkan tingkat kontras dan kekasaran suatu area. Berdasarkan analisis model machine learning Anda, **Variance adalah fitur yang paling dominan dengan tingkat kontribusi (Feature Importance) tertinggi, yakni ~62%**. AI menyadari bahwa blok yang memiliki variansi tinggi hampir selalu lolos dari semua jenis serangan (kompresi, noise, scaling).

---

### E. Spread Spectrum (SS) - Ranah Frekuensi Rendah
> [!NOTE]
> **Spread Spectrum** adalah teknik modulasi di mana bit sinyal informasi disebarkan ke pita frekuensi yang lebih luas menggunakan deretan kode acak semu (Pseudo-Noise / PN Sequence).

*   **Bagaimana cara kerjanya?** Bit informasi (bernilai 1 atau -1) dikalikan dengan deretan matriks acak PN berdistribusi Gauss yang dikunci menggunakan `SECRET_KEY`, lalu ditambahkan ke koefisien frekuensi rendah DCT.
    *   **Rumus Penyisipan:**
        ```text
        Y' = Y + (ALPHA_SS × bit × PN)
        ```
        Di mana:
        *   **Y** = Koefisien DCT asli (sebelum disisipi).
        *   **Y'** = Koefisien DCT stego (setelah disisipi).
        *   **ALPHA_SS** = Parameter kekuatan penyisipan (di `config.py` bernilai 20).
        *   **PN** = Matriks Pseudo-Noise acak yang dibangkitkan dengan kunci rahasia.
*   **Mengapa digunakan pada TA ini?** Sangat tahan banting (*extremely robust*). Karena energi 1 bit disebar secara merata ke seluruh blok melalui deret PN, ketika video diserang atau dikompres (sebagian kecil nilai koefisiennya hilang atau berubah), decoder masih bisa mengekstrak bit tersebut dengan cara melakukan korelasi silang (cross-correlation). Jika hasil korelasi bernilai positif, maka bit diekstrak sebagai 1, jika negatif diekstrak sebagai -1.

---

### F. Quantization Index Modulation (QIM) - Ranah Frekuensi Menengah
> [!NOTE]
> **QIM** adalah teknik steganografi berbasis kuantisasi, di mana nilai koefisien dimodifikasi/dibulatkan agar jatuh pada tingkat kelipatan genap atau ganjil dari sebuah langkah kuantisasi DELTA_QIM (simbol Delta / Δ).

*   **Bagaimana cara kerjanya?** Kita memilih 3 posisi koefisien frekuensi menengah (posisi koordinat DCT `[1,1]`, `[0,2]`, dan `[2,0]`). Nilai koefisien di titik tersebut dibagi dengan parameter `DELTA_QIM` (bernilai 30).
    *   **Bit 1:** Nilai koefisien dibulatkan secara paksa agar indeks kuantisasinya menjadi bilangan **GENAP**.
    *   **Bit -1:** Nilai koefisien dibulatkan secara paksa agar indeks kuantisasinya menjadi bilangan **GANJIL**.
    *   **Rumus Rekonstruksi:**
        ```text
        Nilai Koefisien Baru = Indeks Kuantisasi Terpilih × DELTA_QIM
        ```
*   **Mengapa digunakan pada TA ini?** QIM memiliki kapasitas penyisipan yang tinggi dan decoder bersifat *blind* (dapat langsung membaca bit hanya dengan mengecek apakah indeks koefisiennya ganjil atau genap, tanpa membutuhkan video asli).

---

## 3. Alur Kerja & Pipeline Antar-Skrip (`src/`)

Berikut adalah peta jalan bagaimana data mengalir di dalam project Anda:

```mermaid
graph TD
    A[BOSSbase Dataset] -->|1_dataset_labeling.py| B[dataset_stego.csv]
    B -->|2_train_gradboost.py| C[model_gradboost.pkl]
    D[Testing.mp4 & Logo.png] -->|3_stego_encoder.py + model_gradboost.pkl| E[video_stego.avi & stego_key.json]
    E -->|4_attack_sim.py| F[video_attacked.avi]
    F & E -->|5_stego_decoder.py + stego_key.json| G[Logo_Extracted.png]
    G -->|6_benchmarking.py| H[PSNR, SSIM, BER, NC]
```

### Tahap 1: Ekstraksi Ciri & Pembuatan Dataset (`1_dataset_labeling.py`)
1. Mengambil 500 gambar acak dari dataset standar `BOSSbase`.
2. Tiap gambar dipotong menjadi blok-blok 8x8 secara acak.
3. **Ekstraksi Fitur:** Menghitung 5 ciri statistik (Entropy, Variance, Mean, Edge Density, DCT Energy) untuk tiap blok.
4. **Simulasi Penyisipan:** Menyisipkan bit 1 ke blok tersebut menggunakan metode Hybrid SS + QIM.
5. **Simulasi Serangan:** Blok stego diserang menggunakan 5 jenis serangan berat (Kompresi JPEG kualitas 90, 70, 50, Gaussian Noise, dan Resize 50%).
6. **Pelabelan (Labeling):**
    *   **Label = 1 (Robust):** Jika bit yang diekstrak setelah diserang tetap bernilai 1 (lolos 100% dari seluruh serangan).
    *   **Label = 0 (Fragile/Rapuh):** Jika bit yang diekstrak salah/hancur pada salah satu serangan saja.
7. **Output:** Menyimpan data ciri fisik dan label ke dalam file `dataset_stego.csv` (total sekitar 100.000 baris data).

### Tahap 2: Pelatihan Kecerdasan Buatan (`2_train_gradboost.py`)
1. Membaca file `dataset_stego.csv`.
2. Membagi data menjadi data latih (*training set*) dan data uji (*test set*).
3. Melatih algoritma **Gradient Boosting Classifier**. Model ini belajar memetakan: *"Jika sebuah blok memiliki Variance=X, Entropy=Y, dst, apakah dia akan selamat (Label 1) atau hancur (Label 0)?"*
4. **Output:** Menyimpan model terlatih sebagai file `models/model_gradboost.pkl`. Skrip juga menghasilkan laporan akurasi pelatihan.

### Tahap 3: Penyisipan Watermark Cerdas (`3_stego_encoder.py`)
1. Membuka video asli (`Testing.mp4`) dan memuat logo watermark (`Logooo.png`).
2. Logo dikonversi ke biner hitam-putih ukuran 64x64 piksel (total 4.096 bit dengan nilai 1 dan -1).
3. Memuat Model AI `model_gradboost.pkl`.
4. Untuk setiap 1 detik durasi video (misal 30 frame):
    *   AI memindai dan menghitung skor setiap frame. Skor didapatkan dari jumlah blok di dalam frame tersebut yang diprediksi Robust (Label 1) oleh model Gradient Boosting.
    *   Sistem menyortir frame dan memilih **Top N Frame Terbaik** (di `config.py` dikonfigurasi memilih 2 frame terbaik per detik) sebagai wadah penyisipan.
5. Bit-bit logo disisipkan ke seluruh blok di frame terpilih menggunakan metode Hybrid (SS+QIM).
6. **Redundansi:** Setiap frame juara mendapatkan **satu salinan logo utuh secara penuh** (jika ada 20 frame juara sepanjang video, maka logo disisipkan sebanyak 20 kali secara redundant).
7. **Output:** Menghasilkan `video_stego.avi` (format AVI menggunakan codec MJPG agar tidak ada kehilangan data saat kompresi lokal) dan kunci pembuka `stego_key.json` yang menyimpan indeks frame mana saja yang disisipi.

### Tahap 4: Simulasi Serangan Penguji (`4_attack_sim.py`)
Mensimulasikan manipulasi yang mungkin dilakukan oleh pihak lain atau kompresi otomatis platform sosial media:
*   Serangan kompresi video MP4 dengan berbagai bitrate (rendah, sedang, tinggi).
*   Penambahan noise transmisi (Gaussian Noise).
*   Pengubahan resolusi skala (*scaling*).

### Tahap 5: Pembacaan Watermark (`5_stego_decoder.py`)
1. Membaca video stego yang ingin diverifikasi dan membaca kunci file `stego_key.json`.
2. Berdasarkan file kunci, sistem langsung menuju ke nomor frame yang disisipi (tidak perlu melakukan pemindaian AI ulang, menghindari masalah ketidakcocokan / desync).
3. Mengekstrak bit logo dari masing-masing frame terpilih menggunakan teknik korelasi (untuk SS) dan cek paritas ganjil-genap (untuk QIM).
4. **Majority Voting (Suara Terbanyak):**
    *   Jika sistem mendeteksi ada 20 frame yang disisipi, sistem akan mengumpulkan 20 jawaban untuk piksel posisi (0,0).
    *   Jika 15 frame menjawab "piksel (0,0) adalah Hitam" dan 5 frame menjawab "Putih", maka sistem memutuskan piksel tersebut adalah **Hitam** sesuai suara mayoritas.
5. **Output:** Menyusun kembali bit-bit tersebut menjadi gambar logo visual utuh.

### Tahap 6: Evaluasi Ilmiah (`6_benchmarking.py`)
Menghitung seberapa sukses penelitian TA Anda:
1. **PSNR (Peak Signal-to-Noise Ratio):** Mengukur kemiripan visual video stego dengan asli. Nilai PSNR > 40 dB dianggap sangat baik karena mata manusia tidak dapat melihat perbedaannya.
2. **SSIM (Structural Similarity Index):** Mengukur kemiripan struktur gambar (skala 0 sampai 1.0). Nilai di atas 0.98 menunjukkan kualitas visual yang hampir sempurna.
3. **BER (Bit Error Rate):** Persentase kesalahan bit logo yang diekstrak dibandingkan logo asli. Targetnya adalah BER = 0% atau mendekati nol.
4. **NC (Normalized Correlation):** Mengukur hubungan statistik kemiripan bentuk logo asli dan logo hasil ekstraksi (nilai maksimal 1.0).

---

## 4. Simulasi Pertanyaan Dosen Penguji Sidang (FAQ)

Berikut adalah perkiraan pertanyaan kritis yang sering ditanyakan oleh dosen penguji beserta panduan cara menjawabnya secara ilmiah:

**Tanya: Mengapa Anda menggunakan algoritma Gradient Boosting? Mengapa tidak menggunakan Deep Learning seperti CNN?**
> **Jawab:** Gradient Boosting dipilih karena memiliki akurasi klasifikasi tabular yang sangat tinggi, konsumsi memori yang jauh lebih rendah, dan waktu pemrosesan (*inference time*) yang sangat cepat dibandingkan Deep Learning. Pada steganografi video, kecepatan pemrosesan per frame sangat krusial agar tidak membebani performa CPU saat proses encoding real-time. Selain itu, fitur yang kami gunakan berukuran ringkas (5 dimensi per blok), yang sangat cocok untuk algoritma pohon keputusan seperti Gradient Boosting.

**Tanya: Apa peran parameter `ALPHA_SS` dan `DELTA_QIM` pada file konfigurasi Anda?**
> **Jawab:** Kedua parameter ini mengatur keseimbangan antara *Imperceptibility* (kualitas visual) dan *Robustness* (ketahanan).
> *   `ALPHA_SS` (nilai 20) mengontrol amplitudo penyebaran sinyal noise Spread Spectrum. Semakin tinggi nilainya, semakin tahan logo terhadap serangan, namun video stego akan terlihat memiliki bintik noise halus.
> *   `DELTA_QIM` (nilai 30) adalah langkah kuantisasi. Nilai yang besar membuat pemisahan indeks ganjil dan genap menjadi lebih lebar, sehingga lebih tahan terhadap serangan perubahan nilai piksel, namun kompensasinya adalah distorsi visual yang lebih kentara pada frekuensi menengah. Nilai 20 dan 30 ini adalah titik optimal (*sweet spot*) yang kami temukan setelah melalui eksperimen benchmarking.

**Tanya: Mengapa decoder tidak perlu menggunakan model AI untuk mengekstrak watermark?**
> **Jawab:** Ini adalah bagian dari strategi optimasi efisiensi kami. Jika decoder harus menjalankan model AI untuk memprediksi frame mana yang disisipi, ada risiko kegagalan deteksi jika video sudah mengalami serangan berat (fitur statistik bloknya berubah akibat kompresi). Hal ini dapat menyebabkan desinkronisasi fatal antara encoder dan decoder. Solusinya, encoder menyimpan informasi lokasi frame yang disisipi ke dalam file kunci `stego_key.json`. Decoder cukup membaca file kunci tersebut untuk langsung menuju ke frame target dan mengekstrak data secara instan, aman, dan 100% akurat.

**Tanya: Mengapa Anda memilih output video berformat `.avi` dengan codec MJPG saat proses encoding?**
> **Jawab:** Codec MJPG pada kontainer AVI menggunakan teknik kompresi *intra-frame lossy* berbasis JPEG namun tidak melakukan *inter-frame compression* (seperti kompresi temporal H.264). Hal ini penting untuk memastikan video yang dihasilkan secara lokal disimpan tanpa ada degradasi kualitas temporal tambahan yang tidak terduga dari sistem operasi. Pengujian ketahanan kompresi yang sesungguhnya baru disimulasikan secara terkontrol pada skrip serangan (`4_attack_sim.py`).

**Tanya: Mengapa Anda menempatkan QIM pada koefisien frekuensi menengah DCT, bukan frekuensi tinggi?**
> **Jawab:** Frekuensi tinggi adalah target pertama yang dibuang oleh algoritma kompresi video standar (seperti MPEG atau kompresi sosmed). Jika QIM diletakkan di frekuensi tinggi, watermark akan langsung hilang total setelah kompresi ringan. Dengan menempatkan QIM di frekuensi menengah, informasi tersebut aman dari kompresi namun tetap tidak mengganggu visual utama video yang umumnya berada di frekuensi rendah.
