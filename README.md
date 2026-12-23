# Deteksi Golongan Kendaraan Tol

Project akhir (UAS) mata kuliah Pengolahan Citra Digital.

Sistem menerima foto jalan tol, menandai setiap kendaraan dengan YOLO, menentukan golongan tolnya, lalu menghitung jumlah per golongan. Percobaannya menjawab: **apakah perbaikan citra membantu YOLO saat foto gelap, buram, atau ber-noise?**

| Golongan | Isi |
|---|---|
| I | Sedan, SUV, MPV, pickup, minibus, bus |
| II | Truk 2 gandar |
| III | Truk 3 gandar |
| IV | Truk 4 gandar |
| V | Truk 5 gandar atau lebih |

## 1. Melatih model di Google Colab

1. **Unduh dataset.** Buka [InaTRC di Mendeley Data](https://data.mendeley.com/datasets/kddgphck3b), klik *Download All*, lalu ubah nama file zip-nya menjadi `dataset.zip`. Pengguna Safari: matikan dulu *Settings → General → Open "safe" files after downloading* agar zip tidak otomatis diekstrak.
2. **Unduh kode.** Di halaman GitHub repo ini, klik *Code → Download ZIP*, lalu ubah namanya menjadi `kode.zip`. Ekstrak juga satu salinan di laptop untuk langkah 4.
3. **Unggah ke Google Drive.** Buat folder `uas-pcd` di *My Drive* dan masukkan kedua zip:

   ```
   My Drive/uas-pcd/kode.zip
   My Drive/uas-pcd/dataset.zip
   ```

4. **Buka notebook.** Di [Google Colab](https://colab.research.google.com), pilih *File → Upload notebook*, lalu unggah `notebooks/uas_pcd.ipynb` dari hasil ekstrak `kode.zip`.
5. **Aktifkan GPU.** Pilih *Runtime → Change runtime type → T4 GPU*.
6. **Jalankan sel dari atas.** Berhenti di bagian 3 untuk mencocokkan ID kelas dengan golongan, lalu lanjutkan sampai selesai.

Bila Colab terputus, jalankan ulang dari sel pertama. Pelatihan dilanjutkan dari epoch terakhir, atau dilewati bila sudah selesai. Pengujian di bagian 6 sampai 8 selalu diulang. Untuk melatih dari nol, hapus folder `uas-pcd/keluaran` di Drive.

## 2. Memasukkan hasil ke repo

Unduh `uas-pcd/keluaran/untuk_repo.zip` dari Drive, lalu ekstrak di folder utama repo sehingga ada:

```
models/best.pt               model hasil pelatihan
models/parameter_pcd.json    parameter perbaikan citra terpilih
hasil/                       tabel dan grafik untuk laporan
contoh/                      contoh foto untuk web
```

## 3. Menjalankan web

Butuh Python 3.10 atau lebih baru. GPU tidak wajib.

```bash
python -m venv .venv
```

Aktifkan dengan `source .venv/bin/activate` (Linux/Mac) atau `.venv\Scripts\activate` (Windows), lalu:

```bash
pip install -r requirements.txt
```

```bash
python app.py
```

Buka http://127.0.0.1:7860, unggah foto, pilih perbaikan citra, lalu klik *Deteksi*.

## 4. Mengunggah web ke Hugging Face

Jalankan perintah ini, lalu unggah semua isi folder `space/` ke Space lewat *Files → Contribute → Upload files*:

```bash
python hosting/siapkan.py
```

Space memakai SDK Gradio dan hardware ZeroGPU. Pustakanya diatur di `hosting/requirements.txt`, terpisah dari `requirements.txt`.

## Percobaan

Model dilatih satu kali dengan gambar asli. Data uji lalu dirusak dan diperbaiki, sehingga ada 4 kondisi x 5 perbaikan = 20 pengujian.

| Kondisi | Perbaikan |
|---|---|
| Asli | Tanpa |
| Gelap (kecerahan x 0,35) | Gamma |
| Buram (Gaussian blur, sigma 2,5) | CLAHE |
| Noise (salt-and-pepper 5%) | Filter median |
| | Penajaman (unsharp masking) |

Parameter perbaikan dipilih dengan data validasi, bukan data uji. Hasil utamanya ada di `hasil/percobaan.csv` dan `hasil/peta_map50.png`.

## Keterbatasan

- Gambar latih, validasi, dan uji mungkin berasal dari kamera yang sama. Akurasi di lokasi baru bisa lebih rendah daripada hasil pengujian.
- Model belajar dari sudut CCTV tol. Foto dari pinggir jalan atau jarak dekat bisa memberi hasil lebih buruk.
- Jumlah gandar sulit terlihat bila truk jauh atau tertutup kendaraan lain.
- Sepeda motor tidak termasuk golongan yang dideteksi.
- Kerusakan citra dibuat dengan program, jadi tidak persis sama dengan foto malam atau hujan sungguhan.

## Susunan

| Bagian | Isi |
|---|---|
| `src/pcd.py` | Perusakan, perbaikan, dan ukuran kualitas citra |
| `src/data.py` | Penyiapan dataset |
| `src/deteksi.py` | Deteksi, penghitungan, dan gambar kotak |
| `src/percobaan.py` | Pelatihan, evaluasi, dan percobaan |
| `notebooks/uas_pcd.ipynb` | Alur lengkap untuk Colab |
| `app.py` | Web |
| `hosting/` | Berkas untuk Hugging Face Spaces |
| `tests/` | Uji otomatis: `python -m pytest` |

## Sumber data

InaTRC: Indonesia Toll Road Vehicle Classification Dataset, Mendeley Data, V1, DOI [10.17632/kddgphck3b.1](https://doi.org/10.17632/kddgphck3b.1), lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
