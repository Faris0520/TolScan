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
    assert (hasil < 30).all(axis=2).sum() > 50  # tulisan hitam nama golongan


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


def test_urutan_model_berbeda_ditolak(tmp_path):
    from ultralytics import YOLO
    model = YOLO("yolo11n.yaml")
    model.model.names = dict(enumerate(NAMA_GOLONGAN))
    model.save(tmp_path / "m.pt")
    muat_model(tmp_path / "m.pt", NAMA_GOLONGAN)
    with pytest.raises(ValueError, match="URUTAN_ID"):
        muat_model(tmp_path / "m.pt", NAMA_GOLONGAN[::-1])


def iou(a, b):
    lebar = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    tinggi = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    luas = [(k[2] - k[0]) * (k[3] - k[1]) for k in (a, b)]
    return lebar * tinggi / max(1, sum(luas) - lebar * tinggi)


def test_satu_kendaraan_tidak_dihitung_dua_golongan():
    """Model yang ragu tidak boleh menghasilkan dua kotak bertumpuk beda golongan."""
    from ultralytics import YOLO
    torch.manual_seed(0)
    model = YOLO("yolo11n.yaml")
    # Bobot kelas acak yang besar: kotak bertetangga mendapat golongan berbeda-beda.
    for lapisan in model.model.model[-1].cv3:
        torch.nn.init.normal_(lapisan[-1].weight, std=20)
    model.model.names = {i: NAMA_GOLONGAN[i % 5] for i in range(80)}
    foto = np.random.default_rng(0).integers(0, 255, (320, 320, 3)).astype(np.uint8)
    hasil = deteksi(model, foto, batas=1e-6)
    assert len(hasil) > 10
    dobel = [(a, b) for i, a in enumerate(hasil) for b in hasil[i + 1:]
             if a.golongan != b.golongan and iou(a.kotak, b.kotak) > 0.9]
    assert dobel == []
