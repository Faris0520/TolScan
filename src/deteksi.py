"""Deteksi kendaraan, penghitungan per golongan, dan gambar kotak hasil."""
from dataclasses import dataclass
from pathlib import Path

import cv2

from src.data import NAMA_GOLONGAN

# Warna BGR per golongan, dipilih agar tetap bisa dibedakan penyandang buta warna.
WARNA = {
    "Gol I": (224, 125, 37),    # biru
    "Gol II": (48, 114, 244),   # oranye
    "Gol III": (148, 184, 0),   # hijau toska
    "Gol IV": (0, 166, 242),    # kuning
    "Gol V": (172, 127, 238),   # merah muda
}


@dataclass
class Deteksi:
    golongan: str
    keyakinan: float
    kotak: tuple  # (x1, y1, x2, y2) piksel


def muat_model(path, urutan=None):
    """Muat model golongan tol. `urutan`: nama untuk ID 0-4 yang seharusnya dipakai model."""
    from ultralytics import YOLO

    if not Path(path).exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {path}")
    model = YOLO(str(path))
    if sorted(model.names.values()) != sorted(NAMA_GOLONGAN):
        raise ValueError(f"{path} bukan model golongan tol")
    if urutan is not None and [model.names[i] for i in range(5)] != list(urutan):
        raise ValueError("Model ini dilatih dengan URUTAN_ID yang berbeda. "
                         "Hapus folder keluaran, lalu latih ulang.")
    return model


def deteksi(model, img, batas=0.25):
    """Deteksi pada gambar BGR. Nama golongan diambil dari model.

    agnostic_nms: satu kendaraan hanya mendapat satu golongan, yaitu yang paling yakin.
    """
    kotak = model.predict(img, conf=batas, agnostic_nms=True, verbose=False)[0].boxes
    return [Deteksi(model.names[int(k)], float(y), tuple(round(v) for v in xy))
            for k, y, xy in zip(kotak.cls.tolist(), kotak.conf.tolist(), kotak.xyxy.tolist())]


def hitung(daftar):
    """Jumlah per golongan; golongan yang tidak muncul bernilai 0."""
    jumlah = dict.fromkeys(NAMA_GOLONGAN, 0)
    for d in daftar:
        jumlah[d.golongan] += 1
    return jumlah


def gambar_kotak(img, daftar):
    """Salinan gambar dengan kotak, nama golongan, dan keyakinan."""
    hasil = img.copy()
    tinggi, lebar = img.shape[:2]
    skala = max(0.4, max(tinggi, lebar) / 1600)
    tebal = max(1, round(skala * 2))
    for d in daftar:
        x1, y1, x2, y2 = d.kotak
        warna = WARNA[d.golongan]
        cv2.rectangle(hasil, (x1, y1), (x2, y2), warna, tebal)
        teks = f"{d.golongan} {d.keyakinan:.0%}"
        (w, h), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal)
        # Label di atas kotak, digeser bila keluar dari gambar.
        x = max(0, min(x1, lebar - w - 4))
        y = max(h + 6, y1)
        cv2.rectangle(hasil, (x, y - h - 6), (x + w + 4, y), warna, -1)
        cv2.putText(hasil, teks, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, skala,
                    (0, 0, 0), tebal, cv2.LINE_AA)
    return hasil
