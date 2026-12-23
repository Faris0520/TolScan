from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data import NAMA_GOLONGAN
from src.deteksi import WARNA, Deteksi, deteksi, gambar_kotak, hitung, muat_model


class ModelTiruan:
    """Meniru bagian YOLO yang dipakai: names dan predict()[0].boxes."""

    def __init__(self, kotak, names=None):
        self.names = names or dict(enumerate(NAMA_GOLONGAN))
        self.kotak = kotak  # [(id, keyakinan, (x1, y1, x2, y2))]

    def predict(self, img, conf, **_):
        dipakai = [k for k in self.kotak if k[1] >= conf]
        return [SimpleNamespace(boxes=SimpleNamespace(
            cls=torch.tensor([k[0] for k in dipakai], dtype=torch.float32),
            conf=torch.tensor([k[1] for k in dipakai]),
            xyxy=torch.tensor([k[2] for k in dipakai]).reshape(-1, 4)))]


@pytest.fixture
def img():
    return np.full((100, 200, 3), 50, np.uint8)


def d(golongan):
    return Deteksi(golongan, 0.9, (0, 0, 5, 5))


def test_hitung_kosong():
    assert hitung([]) == {g: 0 for g in NAMA_GOLONGAN}


def test_hitung_campuran_dan_urutan():
    hasil = hitung([d("Gol V"), d("Gol I"), d("Gol I"), d("Gol III")])
    assert list(hasil.items()) == [
        ("Gol I", 2), ("Gol II", 0), ("Gol III", 1), ("Gol IV", 0), ("Gol V", 1)]


def test_nama_dari_model_bukan_posisi(img):
    model = ModelTiruan([(0, 0.8, (1.0, 2.0, 30.0, 40.0))],
                        names=dict(enumerate(NAMA_GOLONGAN[::-1])))
    hasil = deteksi(model, img)
    assert hasil[0].golongan == "Gol V"
    assert hasil[0].kotak == (1, 2, 30, 40)
    assert hasil[0].keyakinan == pytest.approx(0.8)


def test_batas_keyakinan(img):
    model = ModelTiruan([(0, 0.3, (1., 2., 30., 40.)), (1, 0.7, (1., 2., 30., 40.))])
    assert len(deteksi(model, img)) == 2
    assert [x.golongan for x in deteksi(model, img, 0.5)] == ["Gol II"]


def test_tidak_ada_deteksi(img):
    assert deteksi(ModelTiruan([]), img) == []


def test_gambar_kotak(img):
    asal = img.copy()
    hasil = gambar_kotak(img, [Deteksi("Gol II", 0.9, (20, 40, 120, 90))])
    assert np.array_equal(img, asal)
    assert tuple(hasil[90, 70]) == WARNA["Gol II"]


@pytest.mark.parametrize("kotak", [(0, 0, 60, 30), (150, 80, 199, 99)])
def test_label_kotak_di_tepi_tetap_terlihat(img, kotak):
    hasil = gambar_kotak(img, [Deteksi("Gol V", 0.5, kotak)])
    assert (hasil > 200).all(axis=2).sum() > 50  # tulisan putih nama golongan


def test_warna_berbeda():
    assert list(WARNA) == NAMA_GOLONGAN and len(set(WARNA.values())) == 5


def test_model_tidak_ada():
    with pytest.raises(FileNotFoundError):
        muat_model("tidak/ada.pt")


def test_model_bukan_golongan_tol(tmp_path):
    from ultralytics import YOLO
    YOLO("yolo11n.yaml").save(tmp_path / "coco.pt")
    with pytest.raises(ValueError):
        muat_model(tmp_path / "coco.pt")
