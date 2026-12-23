# Rencana Pengerjaan: Deteksi Golongan Kendaraan Tol

Kerjakan tugas berurutan. Centang `- [ ]` setelah tiap langkah selesai.

**Goal:** Notebook Colab untuk melatih dan menguji YOLO pada InaTRC beserta percobaan perbaikan citra, dan web Gradio untuk mendeteksi golongan tol dari satu foto.

**Architecture:** Semua logika ada di paket `src/` yang diuji otomatis. Notebook dan `app.py` hanya memanggilnya, sehingga perbaikan citra di demo sama dengan yang diuji. Notebook menghasilkan folder `models/`, `hasil/`, dan `contoh/` yang disalin ke repo.

**Tech Stack:** Python 3.10+, ultralytics 8.4 (`yolo11n.pt`), OpenCV, scikit-image, pandas, matplotlib, Gradio 6, pytest, nbclient.

**Spec:** `docs/superpowers/specs/2026-12-23-deteksi-golongan-tol-design.md`

## Global Constraints

- Semua fungsi `src/` menerima dan mengembalikan gambar **BGR uint8 (H, W, 3)**. Konversi RGB hanya di `app.py` dan sel tampilan notebook.
- Nama golongan persis: `Gol I`, `Gol II`, `Gol III`, `Gol IV`, `Gol V`.
- Nama kondisi persis: `Asli`, `Gelap`, `Buram`, `Noise`.
- Nama perbaikan persis: `Tanpa`, `Gamma`, `CLAHE`, `Median`, `Penajaman`.
- Masukan model 640 piksel, maksimal 100 epoch, batas keyakinan awal web 0,25.
- Parameter perbaikan dipilih dengan data `val`. Data `test` hanya untuk hasil akhir.
- Dataset tidak masuk repo. InaTRC (CC BY 4.0, DOI 10.17632/kddgphck3b.1) dicantumkan di README dan notebook.
- Teks untuk pengguna berbahasa Indonesia.
- Commit memakai identitas git repo, tanpa baris atribusi tambahan.

## Review Focus

1. Foto HP berukuran besar, misalnya 4000x3000: dikecilkan ke sisi terpanjang 1280 agar filter bekerja pada skala wajar (Tugas 5).
2. Foto HP dengan orientasi EXIF, PNG transparan, atau foto abu-abu: tampil tegak dan tetap diproses (Tugas 5).
3. Colab terputus saat pelatihan: menjalankan ulang notebook melanjutkan dari epoch terakhir, dan tidak melatih ulang bila sudah selesai (Tugas 4).
4. Isi zip dataset terbungkus satu folder tambahan: tetap ditemukan (Tugas 2).
5. ID kelas pada label di luar 0-4, atau urutannya bukan I-V: berhenti dengan pesan jelas, dan urutan bisa diatur di satu tempat (Tugas 2 dan 3).

## Susunan File

| File | Tanggung jawab |
|---|---|
| `src/pcd.py` | Perusakan, perbaikan, PSNR/SSIM, parameter perbaikan |
| `src/data.py` | Menemukan dataset, menghitung kelas, membuat `data.yaml` |
| `src/deteksi.py` | Memuat model, mendeteksi, menghitung, menggambar kotak |
| `src/percobaan.py` | Melatih, mengevaluasi, memilih parameter, menjalankan 20 pengujian |
| `app.py` | Web Gradio |
| `notebooks/uas_pcd.ipynb` | Alur lengkap untuk Colab |
| `tests/buat_data.py` | Dataset tiruan kecil berstruktur InaTRC |

Dua file (`data.py`, `percobaan.py`) ditambahkan dari rancangan supaya logika notebook bisa diuji.

---

### Tugas 1: Pengolahan citra

**Files:** Create `requirements.txt`, `.gitignore`, `src/__init__.py`, `src/pcd.py`; Test `tests/test_pcd.py`

**Interfaces — Produces:**
- `gelapkan(img, faktor=0.35)`, `buramkan(img, sigma=2.5)`, `beri_noise(img, kadar=0.05, seed=0)`
- `KONDISI: list[str]`, `PERBAIKAN: list[str]` sesuai urutan di Global Constraints
- `rusak(img, kondisi: str, seed: int = 0) -> ndarray`
- `PARAM_BAWAAN = {"Gamma": {"g": 2.2}, "CLAHE": {"clip": 2.0}, "Median": {"k": 3}, "Penajaman": {"jumlah": 1.0}}`
- `perbaiki(img, nama: str, param: dict | None = None) -> ndarray`; `param` berbentuk sama dengan `PARAM_BAWAAN`
- `muat_param(path) -> dict`: isi JSON, atau `PARAM_BAWAAN` bila file tidak ada
- `kualitas(asli, hasil) -> tuple[float, float]`: PSNR dan SSIM

- [ ] **Langkah 1: Tulis uji yang gagal.** `img` = gambar acak 120x160 dengan gradasi, seed tetap.

```python
@pytest.mark.parametrize("k", KONDISI)
@pytest.mark.parametrize("p", PERBAIKAN)
def test_bentuk_dan_tipe_tetap(img, k, p):
    asal = img.copy()
    out = perbaiki(rusak(img, k), p)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(img, asal)            # masukan tidak ikut berubah

def test_asli_dan_tanpa_tidak_mengubah(img):
    assert np.array_equal(perbaiki(rusak(img, "Asli"), "Tanpa"), img)

def test_gelap_lalu_gamma(img):
    g = rusak(img, "Gelap")
    assert g.mean() < 0.5 * img.mean() and perbaiki(g, "Gamma").mean() > g.mean()

def test_noise_berulang_dan_kadarnya(img):
    a, b, c = (beri_noise(img, 0.05, s) for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert 0.03 < (a != img).any(axis=2).mean() < 0.06

def test_median_memperbaiki_noise(halus):       # halus = gradasi tanpa tekstur
    n = rusak(halus, "Noise")
    assert kualitas(halus, perbaiki(n, "Median"))[0] > kualitas(halus, n)[0]

def test_penajaman_menaikkan_tepi(img):
    b = rusak(img, "Buram")
    t = lambda x: cv2.Laplacian(x, cv2.CV_64F).var()
    assert t(perbaiki(b, "Penajaman")) > t(b)

def test_clahe_menjaga_warna_abu(abu):          # abu = B, G, dan R sama
    o = perbaiki(abu, "CLAHE").astype(int)
    assert (o.max(axis=2) - o.min(axis=2)).max() <= 3

def test_nama_salah(img):
    with pytest.raises(ValueError): perbaiki(img, "xxx")
    with pytest.raises(ValueError): rusak(img, "xxx")
```

Tambah `test_muat_param`: file tidak ada menghasilkan `PARAM_BAWAAN`; file JSON terbaca kembali sama.

- [ ] **Langkah 2:** `python -m pytest tests/test_pcd.py -q`. Harus gagal karena `src.pcd` belum ada.
- [ ] **Langkah 3: Implementasi.** Gamma: tabel `255*(i/255)**(1/g)`. CLAHE: kanal L pada LAB, grid 8x8. Noise: tiap piksel terpilih menjadi 0 atau 255 di ketiga kanal. Penajaman: `img + jumlah*(img - blur(sigma=2))`.
- [ ] **Langkah 4:** Uji yang sama harus lulus.
- [ ] **Langkah 5:** Commit `feat: tambah fungsi perusakan dan perbaikan citra`.

`requirements.txt`: `ultralytics>=8.4,<9`, `gradio>=6,<7`, `scikit-image`, `pandas`, `matplotlib`, `pytest`, `nbformat`, `nbclient`, `ipykernel`. OpenCV ikut dari ultralytics.
`.gitignore`: `__pycache__/`, `.venv/`, `runs/`, `data/`, `*.pt`, `!models/best.pt`.

### Tugas 2: Dataset

**Files:** Create `src/data.py`, `tests/buat_data.py`; Test `tests/test_data.py`

**Interfaces — Produces:**
- `NAMA_GOLONGAN: list[str]`
- `cari_dataset(folder) -> Path`: folder yang memuat `train/images`, `val/images`, dan `test/images`, dicari sampai kedalaman 3; `FileNotFoundError` bila tidak ada
- `hitung_kelas(root, urutan=NAMA_GOLONGAN) -> DataFrame`: indeks golongan, kolom `train`, `val`, `test`; hanya label yang punya gambar; `ValueError` bila ada ID di luar 0-4
- `buat_yaml(root, keluaran, urutan=NAMA_GOLONGAN) -> Path`: `urutan[i]` = nama untuk ID `i`; `ValueError` bila bukan susunan dari kelima nama
- `tests/buat_data.py`: `buat(folder, n=(40, 10, 10)) -> Path`, gambar 320x320 berisi kotak dengan warna berbeda per kelas, ditambah `classes.txt` di `val/labels` dan `test/labels`

- [ ] **Langkah 1: Tulis uji yang gagal:**
  - `test_zip_terbungkus`: dataset di `tmp/a/b/` ditemukan oleh `cari_dataset(tmp)`.
  - `test_dataset_tidak_ada`: `FileNotFoundError`.
  - `test_file_tanpa_gambar_diabaikan`: jumlah sama dengan hitungan pembuat data walau ada `classes.txt`.
  - `test_id_di_luar_rentang`: label berisi `5 0.5 0.5 0.1 0.1` menghasilkan `ValueError` yang memuat nama file.
  - `test_yaml_urutan`: urutan terbalik tersimpan sebagai `names[0] == "Gol V"`; urutan dengan nama ganda ditolak.
- [ ] **Langkah 2:** `python -m pytest tests/test_data.py -q` harus gagal.
- [ ] **Langkah 3:** Implementasi.
- [ ] **Langkah 4:** Uji harus lulus.
- [ ] **Langkah 5:** Commit `feat: tambah penyiapan dataset InaTRC`.

### Tugas 3: Deteksi dan penghitungan

**Files:** Create `src/deteksi.py`; Test `tests/test_deteksi.py`

**Interfaces — Consumes:** `NAMA_GOLONGAN`. **Produces:**
- `@dataclass Deteksi: golongan: str; keyakinan: float; kotak: tuple[int, int, int, int]`
- `muat_model(path) -> YOLO`: `FileNotFoundError` bila file tidak ada; `ValueError` bila nama kelas model bukan kelima golongan
- `deteksi(model, img, batas=0.25) -> list[Deteksi]`: nama diambil dari `model.names`, bukan dari posisi
- `hitung(daftar) -> dict[str, int]`: selalu lima kunci, berurutan I sampai V
- `gambar_kotak(img, daftar) -> ndarray`: salinan dengan kotak, nama, dan persentase
- `WARNA: dict[str, tuple[int, int, int]]`: lima warna BGR berbeda

- [ ] **Langkah 1: Tulis uji yang gagal** memakai model tiruan yang meniru `predict(...)[0].boxes`:
  - `hitung([])` menghasilkan lima nol; campuran dihitung tepat; urutan kunci benar.
  - Model dengan `names = {0: "Gol V", ...}` dan ID 0 menghasilkan `golongan == "Gol V"`.
  - `gambar_kotak` tidak mengubah masukan, warna kotak sesuai `WARNA`, dan kotak di tepi atas tidak membuat galat.
  - `muat_model("tidak/ada.pt")` menghasilkan `FileNotFoundError`; `YOLO("yolo11n.yaml")` yang disimpan (80 kelas) ditolak dengan `ValueError`.
- [ ] **Langkah 2:** `python -m pytest tests/test_deteksi.py -q` harus gagal.
- [ ] **Langkah 3:** Implementasi.
- [ ] **Langkah 4:** Uji harus lulus.
- [ ] **Langkah 5:** Commit `feat: tambah deteksi dan penghitungan golongan`.

### Tugas 4: Pelatihan dan percobaan

**Files:** Create `src/percobaan.py`; Test `tests/test_percobaan.py`

**Interfaces — Consumes:** Tugas 1-3. **Produces:**
- `latih(data_yaml, keluaran, epoch=100, imgsz=640, bobot="yolo11n.pt") -> Path`: menyalin hasil ke `keluaran/models/best.pt`. Bila file itu ada, langsung dikembalikan. Bila `keluaran/runs/latih/weights/last.pt` ada, pelatihan dilanjutkan.
- `buat_varian(root, split, kondisi, nama, param, tujuan) -> tuple[Path, float, float]`: `data.yaml`, rata-rata PSNR, rata-rata SSIM. Gambar disimpan PNG; seed noise = urutan file.
- `evaluasi(model, data_yaml, split, imgsz=640) -> tuple[dict, DataFrame]`: dict `precision, recall, map50, map50_95`; DataFrame per golongan dengan kolom sama, `NaN` untuk golongan yang tidak ada di data
- `KISI = {"Gamma": ("Gelap", "g", [1.5, 2.2, 3.0]), "CLAHE": ("Gelap", "clip", [1.0, 2.0, 4.0]), "Median": ("Noise", "k", [3, 5]), "Penajaman": ("Buram", "jumlah", [0.5, 1.0, 2.0])}`
- `pilih_param(model, root, kerja, imgsz=640) -> tuple[dict, DataFrame]`: memakai `val`, memilih mAP50-95 tertinggi
- `jalankan(model, root, param, kerja, imgsz=640) -> tuple[DataFrame, DataFrame]`: memakai `test`; tabel pertama 20 baris (`kondisi, perbaikan, precision, recall, map50, map50_95, psnr, ssim`), tabel kedua 100 baris per golongan

- [ ] **Langkah 1: Tulis uji yang gagal** memakai dataset tiruan dan model hasil 3 epoch di CPU, `imgsz=160` (fixture satu kali per sesi):
  - `test_latih_tidak_mengulang`: panggilan kedua tidak mengubah waktu ubah `best.pt`.
  - `test_latih_melanjutkan`: bila hanya `last.pt` yang ada, `YOLO.train` dipanggil dengan `resume=True` (memakai monkeypatch).
  - `test_varian`: jumlah gambar dan isi label sama dengan sumber; `Asli`+`Tanpa` identik piksel demi piksel; dua gambar mendapat pola noise berbeda.
  - `test_pilih_param_hanya_val`: `evaluasi` tidak pernah dipanggil dengan `test`.
  - `test_jalankan`: 20 pasangan unik, 100 baris per golongan, dan folder kerja kosong setelah selesai.
- [ ] **Langkah 2:** `python -m pytest tests/test_percobaan.py -q` harus gagal.
- [ ] **Langkah 3:** Implementasi. Hasil per golongan dibaca lewat `ap_class_index` dan `class_result(i)`, karena `box.maps` mengisi kelas kosong dengan rata-rata.
- [ ] **Langkah 4:** Uji harus lulus.
- [ ] **Langkah 5:** Commit `feat: tambah pelatihan dan percobaan perbaikan citra`.

### Tugas 5: Web

**Files:** Create `app.py`; Test `tests/test_app.py`

**Interfaces — Consumes:** Tugas 1 dan 3. **Produces:**
- `baca_foto(path) -> ndarray`: BGR, orientasi EXIF diterapkan, transparansi dibuang, sisi terpanjang maksimal 1280; `ValueError("File bukan gambar yang bisa dibaca")`
- `proses(path, nama, batas) -> tuple[ndarray, ndarray, str]`: foto diproses (RGB), hasil deteksi (RGB), ringkasan
- `buat_app() -> gr.Blocks`

Ringkasan: `Gol I: 4 | Gol II: 1 | Gol III: 1 | Gol IV: 0 | Gol V: 0 | Total: 6`. Bila kosong, didahului `Tidak ada kendaraan terdeteksi.` Pesan lain: `Unggah foto dulu.` dan `Model belum ada. Letakkan best.pt di folder models/.` Semua pesan galat memakai `gr.Error`.

- [ ] **Langkah 1: Tulis uji yang gagal:**
  - `baca_foto`: 4000x3000 menjadi 1280x960; EXIF 6 bertukar sisi; RGBA dan abu-abu menjadi 3 kanal; file teks menghasilkan `ValueError`; foto kecil tidak diperbesar.
  - `proses` dengan model tiruan: piksel merah pada foto tetap merah di keluaran RGB; ringkasan persis seperti di atas untuk 6 deteksi dan untuk 0 deteksi.
  - `proses(None, ...)` dan model tidak ada menghasilkan `gr.Error` dengan pesan di atas.
- [ ] **Langkah 2:** `python -m pytest tests/test_app.py -q` harus gagal.
- [ ] **Langkah 3:** Implementasi. Letak komponen mengikuti sketsa rancangan; parameter dari `models/parameter_pcd.json`; contoh foto dari `contoh/*.jpg` bila ada.
- [ ] **Langkah 4:** Uji harus lulus.
- [ ] **Langkah 5:** Jalankan `python app.py` dengan model tiruan, unggah foto lewat browser, dan periksa tangkapan layar lebar desktop dan HP.
- [ ] **Langkah 6:** Commit `feat: tambah web deteksi golongan tol`.

### Tugas 6: Notebook dan README

**Files:** Create `notebooks/uas_pcd.ipynb`; Modify `README.md`; Test `tests/test_notebook.py`

**Interfaces — Consumes:** semua tugas sebelumnya. **Produces:** folder `KELUARAN` berisi `models/best.pt`, `models/parameter_pcd.json`, `contoh/*.jpg` (5), `hasil/percobaan.csv`, `hasil/per_golongan.csv`, `hasil/*.png`, dan `untuk_repo.zip` yang memuat ketiga folder itu.

Urutan sel, masing-masing dengan penjelasan singkat:
1. Pengaturan: `ZIP_KODE`, `ZIP_DATASET`, `KELUARAN` (Google Drive), `EPOCH = 100`, `UKURAN = 640`, `URUTAN_ID = NAMA_GOLONGAN`. Bisa ditimpa variabel lingkungan `UAS_*` untuk pengujian. Bagian khusus Colab hanya jalan di Colab: memasang Drive dan mengekstrak `ZIP_KODE`. Repo ini privat, jadi kode diambil dari hasil "Download ZIP" GitHub yang diunggah ke Drive, bukan dengan `git clone`. Folder kode dicari lewat letak `src/pcd.py` karena zip GitHub membungkusnya dalam satu folder.
2. Ekstrak dataset dan tampilkan jumlah kendaraan per golongan (tabel dan grafik).
3. Contoh gambar per ID kelas, untuk mencocokkan `URUTAN_ID` sebelum melatih.
4. Contoh perusakan dan perbaikan citra.
5. Pelatihan.
6. Hasil pada gambar asli: tabel per golongan dan confusion matrix.
7. Pemilihan parameter dengan data validasi.
8. 20 pengujian: tabel, peta warna mAP50 (kondisi x perbaikan), dan tabel per golongan.
9. Contoh deteksi: asli, rusak, diperbaiki.
10. Simpan dan buat `untuk_repo.zip`.

- [ ] **Langkah 1: Tulis uji yang gagal.** `test_notebook_selesai`: jalankan dengan nbclient memakai zip dataset tiruan, `UAS_EPOCH=1`, `UAS_UKURAN=160`; periksa 20 baris `percobaan.csv`, 100 baris `per_golongan.csv`, dan isi `untuk_repo.zip`.
- [ ] **Langkah 2:** `python -m pytest tests/test_notebook.py -q` harus gagal.
- [ ] **Langkah 3:** Buat notebook, tersimpan tanpa keluaran.
- [ ] **Langkah 4:** Uji harus lulus, lalu periksa semua grafik dengan mata.
- [ ] **Langkah 5: README:** gambaran, cara unduh dataset lewat browser, cara mengunggah zip kode dan zip dataset ke Drive, langkah Colab, cara memasukkan `untuk_repo.zip`, cara menjalankan web, struktur folder, sumber data, dan keterbatasan (kebocoran kamera, sudut CCTV).
- [ ] **Langkah 6:** Ikuti README di klon baru dengan virtualenv baru sampai web terbuka.
- [ ] **Langkah 7:** `python -m pytest -q` lulus semua. Commit `feat: tambah notebook percobaan dan panduan`.

## Setelah kode selesai

Dilakukan mahasiswa: unduh InaTRC dan zip kode, unggah keduanya ke Google Drive, jalankan notebook di Colab, lalu masukkan isi `untuk_repo.zip` ke repo. Akurasi golongan baru diketahui setelah langkah ini.
