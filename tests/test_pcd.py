import json

import cv2
import numpy as np
import pytest

from src.pcd import (KONDISI, PARAM_BAWAAN, PERBAIKAN, beri_noise, kualitas,
                     muat_param, perbaiki, rusak)


@pytest.fixture
def img():
    """Gradasi ditambah tekstur acak."""
    acak = np.random.default_rng(0).integers(0, 80, (120, 160, 3))
    gradasi = np.linspace(40, 170, 160)[None, :, None]
    return (gradasi + acak).astype(np.uint8)


@pytest.fixture
def halus():
    """Gradasi tanpa tekstur."""
    baris = np.linspace(40, 200, 160).astype(np.uint8)
    return np.repeat(np.tile(baris, (120, 1))[:, :, None], 3, axis=2)


def ketajaman(x):
    return cv2.Laplacian(x, cv2.CV_64F).var()


def test_nama_kondisi_dan_perbaikan():
    assert KONDISI == ["Asli", "Gelap", "Buram", "Noise"]
    assert PERBAIKAN == ["Tanpa", "Gamma", "CLAHE", "Median", "Penajaman"]


@pytest.mark.parametrize("kondisi", ["Asli", "Gelap", "Buram", "Noise"])
@pytest.mark.parametrize("nama", ["Tanpa", "Gamma", "CLAHE", "Median", "Penajaman"])
def test_bentuk_dan_tipe_tetap(img, kondisi, nama):
    asal = img.copy()
    hasil = perbaiki(rusak(img, kondisi), nama)
    assert hasil.shape == img.shape and hasil.dtype == np.uint8
    assert np.array_equal(img, asal)


def test_asli_dan_tanpa_tidak_mengubah(img):
    assert np.array_equal(perbaiki(rusak(img, "Asli"), "Tanpa"), img)


def test_gelap_lalu_gamma_lebih_terang(img):
    gelap = rusak(img, "Gelap")
    assert gelap.mean() < 0.5 * img.mean()
    assert perbaiki(gelap, "Gamma").mean() > gelap.mean()


def test_buram_mengurangi_ketajaman(img):
    assert ketajaman(rusak(img, "Buram")) < 0.5 * ketajaman(img)


def test_noise_bisa_diulang_dan_kadarnya_sesuai(img):
    a, b, c = (beri_noise(img, 0.05, s) for s in (1, 1, 2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert 0.03 < (a != img).any(axis=2).mean() < 0.06


def test_median_memperbaiki_noise(halus):
    noise = rusak(halus, "Noise")
    assert kualitas(halus, perbaiki(noise, "Median"))[0] > kualitas(halus, noise)[0]


def test_penajaman_menaikkan_ketajaman(img):
    buram = rusak(img, "Buram")
    assert ketajaman(perbaiki(buram, "Penajaman")) > ketajaman(buram)


def test_clahe_tidak_menambah_warna_pada_abu_abu(halus):
    hasil = perbaiki(halus, "CLAHE").astype(int)
    assert (hasil.max(axis=2) - hasil.min(axis=2)).max() <= 3


def test_param_dipakai(img):
    assert perbaiki(img, "Gamma", {"Gamma": {"g": 3.0}}).mean() > \
        perbaiki(img, "Gamma", {"Gamma": {"g": 1.5}}).mean()


def test_nama_salah_ditolak(img):
    with pytest.raises(ValueError):
        perbaiki(img, "xxx")
    with pytest.raises(ValueError):
        rusak(img, "xxx")


def test_kualitas_gambar_sama(img):
    psnr, ssim = kualitas(img, img)
    assert psnr == float("inf") and ssim == pytest.approx(1.0)


def test_muat_param(tmp_path):
    assert muat_param(tmp_path / "tidak_ada.json") == PARAM_BAWAAN
    isi = {**PARAM_BAWAAN, "Median": {"k": 5}}
    (tmp_path / "p.json").write_text(json.dumps(isi))
    assert muat_param(tmp_path / "p.json") == isi
