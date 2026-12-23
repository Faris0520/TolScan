"""Pelatihan YOLO, evaluasi, dan percobaan perbaikan citra."""
import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from src.data import NAMA_GOLONGAN, pasangan
from src.pcd import KONDISI, PARAM_BAWAAN, PERBAIKAN, kualitas, perbaiki, rusak

UKURAN_NILAI = ["precision", "recall", "map50", "map50_95"]

# Perbaikan -> (kondisi sasaran, nama parameter, nilai yang dicoba)
KISI = {
    "Gamma": ("Gelap", "g", [1.5, 2.2, 3.0]),
    "CLAHE": ("Gelap", "clip", [1.0, 2.0, 4.0]),
    "Median": ("Noise", "k", [3, 5]),
    "Penajaman": ("Buram", "jumlah", [0.5, 1.0, 2.0]),
}


def _pelatihan_selesai(last):
    """Benar bila last.pt berasal dari pelatihan yang sudah sampai akhir."""
    isi = torch.load(last, map_location="cpu", weights_only=False)
    # Ultralytics menulis epoch -1 setelah merapikan bobot akhir.
    return isi["epoch"] == -1 or isi["epoch"] + 1 >= isi["train_args"]["epochs"]


def latih(data_yaml, keluaran, epoch=100, imgsz=640, bobot="yolo11n.pt"):
    """Latih model dan simpan ke keluaran/models/best.pt.

    Aman dijalankan ulang: yang sudah selesai dilewati, yang terputus dilanjutkan.
    """
    keluaran = Path(keluaran).resolve()
    akhir = keluaran / "models" / "best.pt"
    if akhir.exists():
        print(f"Model sudah ada, pelatihan dilewati: {akhir}")
        return akhir

    folder_bobot = keluaran / "runs" / "latih" / "weights"
    last = folder_bobot / "last.pt"
    if last.exists():
        if not _pelatihan_selesai(last):
            print("Melanjutkan pelatihan yang terputus.")
            YOLO(str(last)).train(resume=True)
    else:
        YOLO(bobot).train(data=str(data_yaml), epochs=epoch, imgsz=imgsz, patience=20, seed=0,
                          project=str(keluaran / "runs"), name="latih", exist_ok=True)

    akhir.parent.mkdir(parents=True, exist_ok=True)
    sementara = akhir.with_suffix(".tmp")  # supaya best.pt tidak pernah setengah tersalin
    shutil.copyfile(folder_bobot / "best.pt", sementara)
    sementara.replace(akhir)
    return akhir


def _gambar_confusion(matriks, nama, folder):
    """Baris = golongan sebenarnya, kolom = prediksi, warna = persentase per baris."""
    urutan = sorted(nama, key=lambda k: NAMA_GOLONGAN.index(nama[k])) + [len(nama)]
    jumlah = matriks.T[np.ix_(urutan, urutan)].astype(int)
    persen = jumlah / np.maximum(jumlah.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    warna = ax.imshow(persen, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if (i, j) != (5, 5):
                ax.text(j, i, f"{jumlah[i, j]}\n{persen[i, j]:.0%}", ha="center", va="center",
                        fontsize=9, color="white" if persen[i, j] > 0.55 else "#191919")
    ax.set_xticks(range(6), NAMA_GOLONGAN + ["Tidak\nterdeteksi"])
    ax.set_yticks(range(6), NAMA_GOLONGAN + ["Tidak cocok\natau dobel"])
    ax.set(xlabel="Prediksi model", ylabel="Sebenarnya", title="Confusion matrix pada data uji")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(warna, shrink=0.7, format=lambda v, _: f"{v:.0%}")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def evaluasi(model, data_yaml, split, imgsz=640, simpan=None):
    """Nilai keseluruhan (dict) dan per golongan (DataFrame).

    `simpan`: folder untuk confusion_matrix.png, bila diperlukan. Deteksi dengan
    keyakinan di bawah 0,25 tidak ikut dihitung dalam gambar itu.
    """
    with tempfile.TemporaryDirectory() as t:
        opsi = dict(data=str(data_yaml), split=split, imgsz=imgsz, verbose=False, project=t)
        m = model.val(plots=False, **opsi)
        if simpan is not None:
            # mAP butuh semua deteksi, sedangkan confusion matrix hanya yang cukup yakin.
            cm = model.val(plots=True, conf=0.25, **opsi).confusion_matrix.matrix
            _gambar_confusion(cm, model.names, Path(simpan))

    ringkas = dict(zip(UKURAN_NILAI, map(float, m.box.mean_results())))
    per = pd.DataFrame(np.nan, index=NAMA_GOLONGAN, columns=UKURAN_NILAI)
    # Golongan yang ada di data tetapi tidak pernah terdeteksi bernilai 0, bukan kosong.
    for k in np.flatnonzero(m.nt_per_class):
        per.loc[model.names[int(k)]] = 0.0
    for i, k in enumerate(m.box.ap_class_index):
        per.loc[model.names[int(k)]] = [float(v) for v in m.box.class_result(i)]
    return ringkas, per


def buat_varian(root, split, kondisi, nama, param, tujuan, urutan=NAMA_GOLONGAN,
                ukur=True):
    """Tulis salinan split yang sudah dirusak lalu diperbaiki.

    Mengembalikan data.yaml serta rata-rata PSNR dan SSIM terhadap gambar asli
    (NaN bila `ukur` salah, karena penghitungannya lambat).
    """
    tujuan = Path(tujuan).resolve()
    (tujuan / "images").mkdir(parents=True)
    (tujuan / "labels").mkdir()
    nilai = []
    for i, (gambar, label) in enumerate(pasangan(root, split)):
        asli = cv2.imread(str(gambar))
        if asli is None:
            raise ValueError(f"Gambar tidak bisa dibaca: {gambar}")
        hasil = perbaiki(rusak(asli, kondisi, seed=i), nama, param)
        cv2.imwrite(str(tujuan / "images" / f"{gambar.stem}.png"), hasil)
        if label.exists():
            shutil.copy(label, tujuan / "labels")
        nilai.append(kualitas(asli, hasil) if ukur else (np.nan, np.nan))
    jalur = tujuan / "data.yaml"
    jalur.write_text(yaml.safe_dump({
        "path": str(tujuan), "train": "images", "val": "images", "test": "images",
        "names": dict(enumerate(urutan))}))
    psnr, ssim = np.mean(nilai, axis=0)
    return jalur, float(psnr), float(ssim)


def _uji(model, root, split, kondisi, nama, param, kerja, imgsz, ukur=True):
    """Buat satu varian, evaluasi, lalu hapus variannya."""
    tujuan = Path(kerja) / f"{kondisi}_{nama}"
    shutil.rmtree(tujuan, ignore_errors=True)
    urutan = [model.names[i] for i in range(len(model.names))]
    try:
        jalur, psnr, ssim = buat_varian(root, split, kondisi, nama, param, tujuan,
                                        urutan=urutan, ukur=ukur)
        ringkas, per = evaluasi(model, jalur, split, imgsz)
    finally:
        shutil.rmtree(tujuan, ignore_errors=True)
    return ringkas, per, psnr, ssim


def pilih_param(model, root, kerja, imgsz=640):
    """Pilih parameter dengan mAP50-95 tertinggi pada data validasi."""
    terpilih, baris = {}, []
    for nama, (kondisi, kunci, daftar) in KISI.items():
        for nilai in daftar:
            param = {**PARAM_BAWAAN, nama: {kunci: nilai}}
            ringkas, *_ = _uji(model, root, "val", kondisi, nama, param, kerja, imgsz,
                               ukur=False)
            baris.append({"perbaikan": nama, "kondisi": kondisi, "parameter": kunci,
                          "nilai": nilai, "map50_95": ringkas["map50_95"]})
        terbaik = max((b for b in baris if b["perbaikan"] == nama), key=lambda b: b["map50_95"])
        terpilih[nama] = {kunci: terbaik["nilai"]}
    return terpilih, pd.DataFrame(baris)


def jalankan(model, root, param, kerja, imgsz=640):
    """20 pengujian (4 kondisi x 5 perbaikan) pada data uji."""
    baris, semua_per = [], []
    for kondisi in KONDISI:
        for nama in PERBAIKAN:
            ringkas, per, psnr, ssim = _uji(model, root, "test", kondisi, nama, param, kerja, imgsz)
            baris.append({"kondisi": kondisi, "perbaikan": nama, **ringkas,
                          "psnr": psnr, "ssim": ssim})
            per = per.rename_axis("golongan").reset_index()
            per.insert(0, "perbaikan", nama)
            per.insert(0, "kondisi", kondisi)
            semua_per.append(per)
            print(f"{kondisi:6} + {nama:10} mAP50 = {ringkas['map50']:.3f}")
    return pd.DataFrame(baris), pd.concat(semua_per, ignore_index=True)
