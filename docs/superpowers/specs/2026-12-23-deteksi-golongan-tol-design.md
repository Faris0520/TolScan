# Rancangan: Deteksi Golongan Kendaraan Tol dengan YOLO dan Perbaikan Citra

Tanggal: 2026-12-23. Status: menunggu persetujuan.

Tanda **(usulan)** berarti keputusan perancang yang belum dibahas dan boleh diubah.

## Tujuan

Project akhir (UAS) mata kuliah Pengolahan Citra Digital. Sistem menerima foto
jalan tol, menandai setiap kendaraan, menentukan golongan tolnya (I sampai V),
lalu menghitung jumlah per golongan.

Pertanyaan yang dijawab laporan: **apakah perbaikan citra membantu YOLO saat
foto gelap, buram, atau ber-noise?** Jawaban "tidak" atau "hanya pada kondisi
tertentu" tetap hasil yang sah.

## Hasil akhir

1. Notebook Google Colab: latih model, uji, percobaan PCD, grafik, dan tabel.
2. Aplikasi web untuk mengunggah satu foto dan melihat hasil deteksinya.

## Tidak termasuk

- Video, kamera langsung, dan pelacakan kendaraan. Bisa ditambahkan belakangan.
- Perhitungan tarif rupiah, pembacaan plat nomor, dan deteksi sepeda motor.
- Penulisan laporan dan slide. Notebook menyediakan grafik dan tabelnya. **(usulan)**

## Yang harus dihindari

- Project yang hanya menjalankan YOLO tanpa bahasan pengolahan citra.
- Angka akurasi yang tampak bagus karena parameter disetel memakai data uji.

## Pilihan yang dipertimbangkan

| Pilihan | Kelebihan | Kekurangan |
|---|---|---|
| A. Notebook saja | Paling cepat | Demo kurang menarik |
| **B. Notebook dan web foto (dipilih)** | Demo jelas, ukuran pas untuk UAS | Hanya menghitung per foto |
| C. B ditambah hitung video | Paling mengesankan | Perlu video tol; risiko terhitung ganda atau terlewat |

B dipilih karena demonya kuat tanpa bergantung pada video tol.

## Data

InaTRC, https://data.mendeley.com/datasets/kddgphck3b (DOI 10.17632/kddgphck3b.1),
lisensi CC BY 4.0, wajib dicantumkan sumbernya.

- 3.250 gambar CCTV: 2.600 latih, 325 validasi, 325 uji. Label kotak format YOLO.
- Struktur: `train`, `val`, `test`, masing-masing berisi `images` dan `labels`.
- Rata-rata sekitar 70 KB per gambar, jadi totalnya kira-kira 230 MB.
- Folder label `val` dan `test` masing-masing punya satu file `.txt` tanpa
  gambar pasangan. Notebook mengabaikan file seperti ini.

| Golongan | Isi |
|---|---|
| I | Sedan, SUV, MPV, pickup, minibus, bus |
| II | Truk 2 gandar |
| III | Truk 3 gandar |
| IV | Truk 4 gandar |
| V | Truk 5 gandar atau lebih |

Batasan:

- Unduhan dilindungi verifikasi browser, sehingga tidak bisa diotomatiskan.
  Mahasiswa menekan "Download All" di browser, lalu mengunggah zip ke Google Drive.
- Jumlah kendaraan per golongan belum diketahui. Notebook menghitungnya sebelum
  pelatihan. Golongan dengan data sedikit tetap dipakai dan dibahas di laporan.
- Urutan ID kelas di label dicocokkan dengan golongan lewat contoh gambar
  sebelum pelatihan.
- Nomor gambar latih, validasi, dan uji berselang-seling. Gambar dari kamera yang
  sama mungkin ada di ketiganya, sehingga akurasi bisa lebih tinggi daripada di
  lokasi baru. Ini ditulis sebagai keterbatasan.

## Model

- YOLO ukuran nano dari pustaka Ultralytics, sudah dilatih sebelumnya, lalu
  dilatih ulang dengan InaTRC di GPU Colab. **(usulan)**
- Ukuran masukan 640 piksel, maksimal 100 epoch, berhenti lebih awal bila hasil
  validasi tidak membaik. **(usulan)**
- Dilatih satu kali dengan gambar asli. Model yang sama dipakai di semua percobaan.
- Bobot terbaik disimpan sebagai `models/best.pt` di repo.

## Percobaan PCD

Gambar uji dirusak dengan sengaja, diperbaiki, lalu dideteksi.

| Kondisi | Cara membuat |
|---|---|
| Asli | Tanpa perubahan |
| Gelap | Kecerahan diturunkan |
| Buram | Gaussian blur |
| Noise | Salt-and-pepper |

| Perbaikan | Sasaran utama |
|---|---|
| Tanpa | Pembanding |
| Gamma | Gelap |
| CLAHE (kanal kecerahan saja) | Gelap, kontras rendah |
| Median | Noise |
| Penajaman (unsharp masking) **(usulan)** | Buram |

Penajaman ditambahkan karena gamma, CLAHE, dan median tidak ditujukan untuk
memperbaiki gambar buram.

- Semua pasangan diuji: 4 kondisi x 5 perbaikan = 20 pengujian.
- Kekuatan perusakan ditetapkan di awal. Parameter perbaikan dipilih memakai data
  validasi, lalu dikunci sebelum data uji dipakai.
- Noise memakai seed tetap agar hasil bisa diulang.
- Perbaikan tidak mengubah ukuran gambar, sehingga label tetap berlaku.

Ukuran yang dilaporkan:

- Deteksi: precision, recall, mAP50, dan mAP50-95, keseluruhan dan per golongan.
- Confusion matrix pada gambar asli.
- Kualitas citra: PSNR dan SSIM terhadap gambar asli. **(usulan)**
- Contoh gambar: asli, rusak, diperbaiki, beserta hasil deteksinya.

Tidak ada target akurasi yang dijanjikan karena sebaran datanya belum diketahui.

## Aplikasi web

Dibuat dengan Gradio karena bisa dijalankan dari laptop maupun Colab. **(usulan)**

```
[ Unggah foto ]   Perbaikan: [Tanpa | CLAHE | Gamma | Median | Penajaman]
                  Batas keyakinan: ----o------ 0,25

+----------------------+----------------------+
|  Foto yang diproses  |    Hasil deteksi     |
+----------------------+----------------------+
Gol I: 4  Gol II: 1  Gol III: 1  Gol IV: 0  Gol V: 0   Total: 6
```

- Foto kiri memperlihatkan hasil perbaikan yang dipilih. "Tanpa" menampilkan foto asli.
- Tiap golongan memakai warna kotak berbeda, dengan nama golongan dan persentase
  keyakinan.
- Jika tidak ada kendaraan, tampil "Tidak ada kendaraan terdeteksi" dan jumlah nol.
- Jika file bukan gambar atau `models/best.pt` belum ada, tampil pesan yang jelas.
- Tersedia beberapa contoh foto dari data uji.

Model belajar dari sudut CCTV tol. Foto dari pinggir jalan atau jarak dekat bisa
memberi hasil lebih buruk. Demo sebaiknya memakai data uji atau foto dari
jembatan penyeberangan.

## Susunan

| Bagian | Tugas |
|---|---|
| `src/pcd.py` | Fungsi perusakan dan perbaikan citra |
| `src/deteksi.py` | Memuat model, mendeteksi, menghitung per golongan |
| `notebooks/uas_pcd.ipynb` | Data, pelatihan, pengujian, percobaan, grafik |
| `app.py` | Tampilan web |
| `tests/` | Uji fungsi citra dan penghitungan |
| `README.md` | Cara menyiapkan data, melatih, dan menjalankan web |

Notebook dan web memakai `src/pcd.py` yang sama, sehingga perbaikan di demo sama
persis dengan yang diuji di laporan. Dataset tidak dimasukkan ke repo.

## Langkah manual

Tiga langkah tidak bisa diotomatiskan karena unduhan dataset butuh browser dan
pelatihan butuh GPU:

1. Unduh dataset lewat browser, lalu unggah zip ke Google Drive.
2. Jalankan notebook di Google Colab.
3. Masukkan `best.pt` ke folder `models/` di repo.

Sebelum `best.pt` tersedia, web diuji dengan model YOLO bawaan. Itu membuktikan
alurnya berjalan, bukan akurasi golongan.

## Selesai jika

1. Notebook berjalan dari awal sampai akhir di Colab dan menghasilkan 20 baris
   hasil percobaan, grafik, serta confusion matrix.
2. Web menampilkan kotak, golongan, dan jumlah yang benar-benar sesuai keluaran model.
3. Uji otomatis lulus.
4. Orang lain bisa menjalankan web hanya dengan mengikuti README.

## Diserahkan kepada pembuat

Nilai parameter perusakan dan perbaikan, warna, ukuran batch, dan rincian grafik.

## Belum diketahui

Deadline dan ketentuan dosen belum disebutkan. Bila ada syarat seperti dataset
sendiri atau metode tertentu, rancangan ini perlu disesuaikan.
