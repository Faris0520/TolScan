"""Perusakan dan perbaikan citra. Semua gambar BGR uint8 (tinggi, lebar, 3)."""
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

KONDISI = ["Asli", "Gelap", "Buram", "Noise"]
PERBAIKAN = ["Tanpa", "Gamma", "CLAHE", "Median", "Penajaman"]

PARAM_BAWAAN = {
    "Gamma": {"g": 2.2},
    "CLAHE": {"clip": 2.0},
    "Median": {"k": 3},
    "Penajaman": {"jumlah": 1.0},
}


# --- Perusakan ---

def gelapkan(img, faktor=0.35):
    """Kalikan semua piksel dengan faktor < 1."""
    return cv2.convertScaleAbs(img, alpha=faktor)


def buramkan(img, sigma=2.5):
    """Gaussian blur."""
    return cv2.GaussianBlur(img, (0, 0), sigma)


def beri_noise(img, kadar=0.05, seed=0):
    """Salt-and-pepper: sebagian piksel menjadi hitam atau putih."""
    acak = np.random.default_rng(seed).random(img.shape[:2])
    hasil = img.copy()
    hasil[acak < kadar / 2] = 0
    hasil[acak > 1 - kadar / 2] = 255
    return hasil


def rusak(img, kondisi, seed=0):
    if kondisi == "Asli":
        return img.copy()
    if kondisi == "Gelap":
        return gelapkan(img)
    if kondisi == "Buram":
        return buramkan(img)
    if kondisi == "Noise":
        return beri_noise(img, seed=seed)
    raise ValueError(f"Kondisi tidak dikenal: {kondisi}")


# --- Perbaikan ---

def _gamma(img, g):
    """Mencerahkan bagian gelap: s = 255 * (r / 255) ** (1 / g)."""
    tabel = 255 * (np.arange(256) / 255) ** (1 / g)
    return cv2.LUT(img, np.round(tabel).astype(np.uint8))


def _clahe(img, clip):
    """Pemerataan histogram adaptif pada kanal kecerahan (L) saja."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _median(img, k):
    return cv2.medianBlur(img, k)


def _penajaman(img, jumlah):
    """Unsharp masking: tambahkan selisih gambar dengan versi buramnya."""
    buram = cv2.GaussianBlur(img, (0, 0), 2)
    return cv2.addWeighted(img, 1 + jumlah, buram, -jumlah, 0)


_FUNGSI = {"Gamma": _gamma, "CLAHE": _clahe, "Median": _median, "Penajaman": _penajaman}


def perbaiki(img, nama, param=None):
    """Terapkan satu perbaikan. `param` berbentuk sama dengan PARAM_BAWAAN."""
    if nama == "Tanpa":
        return img.copy()
    if nama not in _FUNGSI:
        raise ValueError(f"Perbaikan tidak dikenal: {nama}")
    return _FUNGSI[nama](img, **(param or PARAM_BAWAAN)[nama])


def muat_param(path):
    """Parameter hasil pemilihan di notebook, atau nilai bawaan bila belum ada."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else PARAM_BAWAAN


# --- Kualitas citra ---

def kualitas(asli, hasil):
    """PSNR (dB) dan SSIM terhadap gambar asli. PSNR gambar identik = tak hingga."""
    if np.array_equal(asli, hasil):
        return float("inf"), 1.0
    psnr = peak_signal_noise_ratio(asli, hasil, data_range=255)
    ssim = structural_similarity(asli, hasil, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)
