---
title: Deteksi Golongan Kendaraan
emoji: 🚚
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: Hitung kendaraan tol per golongan dari satu foto
---

# Deteksi Golongan Kendaraan Tol

Project akhir mata kuliah Pengolahan Citra Digital. Unggah foto jalan tol, pilih perbaikan citra, lalu klik *Deteksi*. Hasilnya berupa kotak pada setiap kendaraan dan jumlah per golongan.

| Golongan | Isi |
|---|---|
| I | Sedan, SUV, MPV, pickup, minibus, bus |
| II | Truk 2 gandar |
| III | Truk 3 gandar |
| IV | Truk 4 gandar |
| V | Truk 5 gandar atau lebih |

Model YOLO11n dilatih dengan gambar CCTV tol dan mencapai mAP50 0,820 pada data uji. Foto dari pinggir jalan atau jarak dekat bisa memberi hasil lebih buruk. Sepeda motor tidak dideteksi.

## Sumber data

Data latih dan foto contoh berasal dari InaTRC: Indonesia Toll Road Vehicle Classification Dataset, Mendeley Data, V1, DOI [10.17632/kddgphck3b.1](https://doi.org/10.17632/kddgphck3b.1), lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
