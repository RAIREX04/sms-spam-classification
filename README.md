# IMPLEMENTASI ALGORITMA MULTINOMIAL NAIVE BAYES UNTUK KLASIFIKASI PESAN SMS SPAM DAN NON-SPAM BERBASIS WEB

**Smart SMS Spam Detector** adalah aplikasi Streamlit lokal untuk mengeksplorasi dataset, mengklasifikasikan SMS, dan menjelaskan hasil evaluasi. Seluruh prediksi diproses di komputer yang menjalankan aplikasi.

## Instalasi di Windows PowerShell

Proyek diuji dengan Python 3.14.4. Dari PowerShell, jalankan:

```powershell
git clone https://github.com/RAIREX04/sms-spam-classification.git
cd sms-spam-classification
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset

Letakkan `sms+spam+collection.zip` di `data/`. ZIP yang disertakan merupakan salinan file pengguna. Pembaca juga menerima file hasil ekstraksi bernama `SMSSpamCollection` di dalam `data/`. Dataset terdiri dari dua kolom tanpa header yang dipisahkan tab. Label `ham` berarti pesan biasa dan `spam` berarti spam. Sumber: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

Unduh [ZIP resmi UCI](https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip). Dataset dibuat oleh Tiago Almeida dan Jos Hidalgo. Rujukan dataset adalah Almeida, T. & Hidalgo, J. (2011), *SMS Spam Collection*, UCI Machine Learning Repository, [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84). Dataset tersedia dengan lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). ZIP disertakan dalam bentuk aslinya.

Pandas membaca teks UTF-8, dengan Latin-1 sebagai cadangan jika decoding gagal. Skrip merapikan spasi di kedua ujung kolom dan menyeragamkan label menjadi huruf kecil. Baris dengan label atau isi kosong dibuang. Jika pasangan label dan pesan sama, hanya baris pertama dipertahankan. Pembersihan berlangsung di memori.

| Data | Non-Spam | Spam | Total |
|---|---:|---:|---:|
| Asli | 4.827 | 747 | 5.574 |
| Setelah pembersihan | 4.518 | 642 | 5.160 |

Ada 0 label kosong, 0 pesan kosong, dan 414 baris duplikat yang dihapus.

## Training dan menjalankan aplikasi

```powershell
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan di terminal. Tekan Ctrl+C untuk menghentikan server. Jika model dan metrik sudah tersedia di `models/`, langsung jalankan perintah Streamlit. Situs memuat pipeline menggunakan `st.cache_resource` dan data menggunakan `st.cache_data`. Waktu modifikasi file menjadi bagian dari kunci cache.

## Metode dan hasil evaluasi

Pembagian terstratifikasi 80:20 dengan `random_state=42` menghasilkan 4.128 SMS latih dan 1.032 SMS uji. Pipeline mempelajari kosakata serta bobot IDF dari data latih, lalu melatih MultinomialNB dengan parameter smoothing tetap `alpha=0.1`. Untuk SMS baru, pipeline menerapkan transformasi yang sudah dipelajari dan memilih kelas dengan estimasi probabilitas tertinggi.

| Metrik pada data uji | Hasil |
|---|---:|
| Accuracy keseluruhan | 98,26% |
| Precision spam | 96,61% |
| Recall spam | 89,06% |
| F1-score spam | 92,68% |

| Label aktual | Prediksi Non-Spam | Prediksi Spam |
|---|---:|---:|
| Non-Spam | 900 | 4 |
| Spam | 14 | 114 |

Dari 118 SMS yang ditandai spam, 114 benar-benar spam (precision). Dari 128 spam aktual, 114 berhasil ditemukan (recall). Pipeline tersimpan di `models/sms_spam_model.pkl`. Laporan per kelas, rata-rata makro dan berbobot, ukuran pembagian, statistik dataset, dan confusion matrix tersimpan di `models/metrics.json`.

## Demonstrasi untuk dosen

1. Buka **Dashboard** dan jelaskan mengapa jumlah SMS biasa yang lebih besar membuat accuracy saja kurang informatif.
2. Buka **Dataset**, bandingkan jumlah asli dengan jumlah bersih, lalu pilih filter Spam untuk melihat 642 pesan.
3. Buka **Klasifikasi SMS**. Klik **Contoh promosi** lalu **Analisis Pesan**, dan ulangi untuk **Contoh percakapan**. Hasil uji masing-masing Spam (99,96%) dan Non-Spam (99,94%). Kosongkan kolom dan klik analisis untuk memperlihatkan validasi. Probabilitas merupakan estimasi model. Kinerja pada teks bahasa Indonesia belum dievaluasi.
4. Buka **Evaluasi Model**. Tunjukkan 14 spam yang terlewat serta 4 pesan biasa yang keliru ditandai spam pada heatmap.

## Verifikasi

Pembacaan ZIP dan hasil ekstraksi memberi data identik. Hash SHA-256 salinan ZIP sama dengan file sumber. Training berhasil, dan pipeline yang dimuat kembali menghasilkan confusion matrix yang sama pada data uji. Tidak ada teks identik yang muncul di kedua bagian data sesudah pembersihan.

Streamlit AppTest memeriksa keempat halaman, filter kategori, kedua contoh prediksi, validasi input berisi spasi, dan tampilan ketika file model atau metrik belum tersedia. Server lokal memberikan HTTP 200 dan status kesehatan `ok`.
