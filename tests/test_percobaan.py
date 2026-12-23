import math
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml

import src.percobaan as pc
from src.data import NAMA_GOLONGAN, buat_yaml
from src.deteksi import muat_model
from src.pcd import PARAM_BAWAAN
from tests.buat_data import buat

UKURAN = 160


@pytest.fixture(scope="session")
def kerja(tmp_path_factory):
    """Dataset tiruan dan model 3 epoch dari bobot acak."""
    t = tmp_path_factory.mktemp("percobaan")
    akar = buat(t / "data")
    data_yaml = buat_yaml(akar, t / "data.yaml")
    keluaran = t / "keluaran"
    best = pc.latih(data_yaml, keluaran, epoch=3, imgsz=UKURAN, bobot="yolo11n.yaml")
    return SimpleNamespace(akar=akar, yaml=data_yaml, keluaran=keluaran, best=best)


def test_latih_menghasilkan_model_golongan(kerja):
    assert kerja.best == kerja.keluaran / "models" / "best.pt"
    assert list(muat_model(kerja.best).names.values()) == NAMA_GOLONGAN


def test_latih_tidak_mengulang(kerja):
    sebelum = kerja.best.stat().st_mtime_ns
    assert pc.latih(kerja.yaml, kerja.keluaran, epoch=3, imgsz=UKURAN) == kerja.best
    assert kerja.best.stat().st_mtime_ns == sebelum


def test_latih_melanjutkan_yang_terputus(tmp_path, monkeypatch):
    bobot = tmp_path / "runs" / "latih" / "weights"
    bobot.mkdir(parents=True)
    torch.save({"epoch": 0, "train_args": {"epochs": 3}}, bobot / "last.pt")
    panggilan = []

    class YOLOTiruan:
        def __init__(self, path):
            self.path = str(path)

        def train(self, **kw):
            panggilan.append((self.path, kw))
            (bobot / "best.pt").write_bytes(b"best")

    monkeypatch.setattr(pc, "YOLO", YOLOTiruan)
    hasil = pc.latih(tmp_path / "data.yaml", tmp_path)
    assert panggilan == [(str(bobot / "last.pt"), {"resume": True})]
    assert hasil.read_bytes() == b"best"


@pytest.mark.parametrize("epoch_terakhir", [-1, 2])  # -1 = sudah dirapikan ultralytics
def test_latih_selesai_tapi_belum_tersalin(kerja, tmp_path, monkeypatch, epoch_terakhir):
    """Colab terputus tepat setelah pelatihan selesai: cukup salin, jangan melatih lagi."""
    shutil.copytree(kerja.keluaran / "runs", tmp_path / "runs")
    last = tmp_path / "runs/latih/weights/last.pt"
    isi = torch.load(last, map_location="cpu", weights_only=False)
    isi["epoch"] = epoch_terakhir
    torch.save(isi, last)

    def dilarang(*_, **__):
        raise AssertionError("melatih lagi")

    monkeypatch.setattr(pc.YOLO, "train", dilarang)
    hasil = pc.latih(kerja.yaml, tmp_path, epoch=3, imgsz=UKURAN)
    assert list(muat_model(hasil).names.values()) == NAMA_GOLONGAN


def varian(kerja, tujuan, kondisi, nama):
    return pc.buat_varian(kerja.akar, "test", kondisi, nama, PARAM_BAWAAN, tujuan)


def test_varian_asli_identik(kerja, tmp_path):
    jalur, psnr, ssim = varian(kerja, tmp_path / "v", "Asli", "Tanpa")
    sumber = sorted((kerja.akar / "test/images").iterdir())
    hasil = sorted((tmp_path / "v/images").iterdir())
    assert [x.stem for x in sumber] == [x.stem for x in hasil]
    for a, b in zip(sumber, hasil):
        assert np.array_equal(cv2.imread(str(a)), cv2.imread(str(b)))
        assert (tmp_path / "v/labels" / f"{a.stem}.txt").read_text() == \
            (kerja.akar / "test/labels" / f"{a.stem}.txt").read_text()
    assert psnr == math.inf and ssim == 1.0
    assert yaml.safe_load(jalur.read_text())["names"][0] == "Gol I"


def test_varian_pola_noise_berbeda_tiap_gambar(kerja, tmp_path):
    _, psnr, ssim = varian(kerja, tmp_path / "v", "Noise", "Tanpa")
    pola = []
    for f in sorted((tmp_path / "v/images").iterdir())[:2]:
        asli = cv2.imread(str(kerja.akar / "test/images" / f"{f.stem}.jpg"))
        pola.append((cv2.imread(str(f)) != asli).any(axis=2))
    assert not np.array_equal(*pola)
    assert 5 < psnr < 40 and 0 < ssim < 1


def test_varian_memakai_urutan(kerja, tmp_path):
    jalur, *_ = pc.buat_varian(kerja.akar, "test", "Asli", "Tanpa", PARAM_BAWAAN,
                               tmp_path / "v", urutan=NAMA_GOLONGAN[::-1])
    assert yaml.safe_load(jalur.read_text())["names"][0] == "Gol V"


def test_evaluasi_golongan_tanpa_data_nan_dan_tak_terdeteksi_nol(tmp_path):
    from ultralytics import YOLO
    akar = buat(tmp_path / "d", n=(1, 1, 1))  # hanya Gol I dan Gol II
    data_yaml = buat_yaml(akar, tmp_path / "d.yaml")
    acak = YOLO("yolo11n.yaml")
    acak.model.names = dict(enumerate(NAMA_GOLONGAN))
    ringkas, per = pc.evaluasi(acak, data_yaml, "test", UKURAN)
    assert ringkas["map50"] == 0
    assert per.loc["Gol I", "map50"] == 0 and per.loc["Gol II", "map50"] == 0
    assert per.loc[["Gol III", "Gol IV", "Gol V"]].isna().all().all()


def test_evaluasi_simpan_confusion_matrix(kerja, tmp_path):
    ringkas, per = pc.evaluasi(muat_model(kerja.best), kerja.yaml, "test", UKURAN,
                               simpan=tmp_path)
    assert (tmp_path / "confusion_matrix.png").exists()
    assert set(ringkas) == {"precision", "recall", "map50", "map50_95"}
    assert list(per.index) == NAMA_GOLONGAN and list(per.columns) == list(ringkas)


def test_confusion_matrix_hanya_deteksi_di_atas_batas(kerja, tmp_path, monkeypatch):
    matriks = []
    monkeypatch.setattr(pc, "_gambar_confusion", lambda m, *_: matriks.append(m.copy()))
    model = muat_model(kerja.best)
    pc.evaluasi(model, kerja.yaml, "test", UKURAN, simpan=tmp_path)
    gambar = str(kerja.akar / "test/images")
    diharapkan = sum(len(r.boxes) for r in model.predict(gambar, conf=0.25, imgsz=UKURAN,
                                                         verbose=False))
    assert matriks[0][:5].sum() == diharapkan
    assert matriks[0][:, :5].sum() == 20  # semua kendaraan sebenarnya tetap terhitung


def test_pilih_param_hanya_val_dan_mengambil_terbaik(kerja, tmp_path, monkeypatch):
    split_varian, split_nilai = [], []
    asli = pc.buat_varian

    def varian_diintip(root, split, kondisi, nama, param, tujuan, **kw):
        split_varian.append(split)
        varian_diintip.terakhir = param[nama]
        return asli(root, split, kondisi, nama, param, tujuan, **kw)

    def nilai_tiruan(model, data_yaml, split, imgsz=640):
        split_nilai.append(split)
        # Nilai tengah dibuat terbaik: g=2.2, clip=2.0, k=5, jumlah=1.0
        baik = varian_diintip.terakhir in ({"g": 2.2}, {"clip": 2.0}, {"k": 5}, {"jumlah": 1.0})
        return {"map50_95": 0.9 if baik else 0.1}, None

    monkeypatch.setattr(pc, "buat_varian", varian_diintip)
    monkeypatch.setattr(pc, "evaluasi", nilai_tiruan)
    param, tabel = pc.pilih_param(muat_model(kerja.best), kerja.akar, tmp_path / "k", UKURAN)
    assert param == {"Gamma": {"g": 2.2}, "CLAHE": {"clip": 2.0},
                     "Median": {"k": 5}, "Penajaman": {"jumlah": 1.0}}
    assert set(split_varian) == {"val"} and set(split_nilai) == {"val"}
    assert len(tabel) == 11


def test_pilih_param_tidak_menghitung_kualitas(kerja, tmp_path, monkeypatch):
    """PSNR/SSIM lambat dan tidak dipakai untuk memilih parameter."""
    def dilarang(*_):
        raise AssertionError("kualitas dihitung")

    monkeypatch.setattr(pc, "kualitas", dilarang)
    monkeypatch.setattr(pc, "evaluasi", lambda *a, **k: ({"map50_95": 0.5}, None))
    pc.pilih_param(muat_model(kerja.best), kerja.akar, tmp_path / "k", UKURAN)


def test_jalankan(kerja, tmp_path):
    hasil, per = pc.jalankan(muat_model(kerja.best), kerja.akar, PARAM_BAWAAN,
                             tmp_path / "k", UKURAN)
    assert list(hasil.columns) == ["kondisi", "perbaikan", "precision", "recall",
                                   "map50", "map50_95", "psnr", "ssim"]
    assert len(hasil) == 20 and not hasil.duplicated(["kondisi", "perbaikan"]).any()
    assert len(per) == 100
    assert not (tmp_path / "k").exists() or not any((tmp_path / "k").iterdir())
