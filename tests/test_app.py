import json

import gradio as gr
import numpy as np
import pytest
from PIL import Image

import app
from tests.test_deteksi import ModelTiruan


def simpan(tmp_path, img, nama="foto.png", **kw):
    img.save(tmp_path / nama, **kw)
    return tmp_path / nama


def test_foto_besar_dikecilkan(tmp_path):
    assert app.baca_foto(simpan(tmp_path, Image.new("RGB", (4000, 3000)))).shape == (960, 1280, 3)


def test_foto_kecil_tidak_diperbesar(tmp_path):
    assert app.baca_foto(simpan(tmp_path, Image.new("RGB", (200, 100)))).shape == (100, 200, 3)


def test_orientasi_exif(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    jalur = simpan(tmp_path, Image.new("RGB", (200, 100)), "foto.jpg", exif=exif)
    assert app.baca_foto(jalur).shape == (200, 100, 3)


@pytest.mark.parametrize("mode", ["RGBA", "L", "P", "LA"])
def test_mode_lain_menjadi_tiga_kanal(tmp_path, mode):
    assert app.baca_foto(simpan(tmp_path, Image.new(mode, (60, 40)))).shape == (40, 60, 3)


def test_urutan_kanal_bgr(tmp_path):
    img = app.baca_foto(simpan(tmp_path, Image.new("RGB", (60, 40), (255, 0, 0))))
    assert tuple(img[0, 0]) == (0, 0, 255)


def test_bukan_gambar(tmp_path):
    (tmp_path / "a.jpg").write_text("bukan gambar")
    with pytest.raises(ValueError, match="File bukan gambar yang bisa dibaca"):
        app.baca_foto(tmp_path / "a.jpg")


@pytest.fixture
def merah(tmp_path):
    return simpan(tmp_path, Image.new("RGB", (300, 200), (255, 0, 0)))


def test_proses_enam_kendaraan(merah, monkeypatch):
    kotak = [(k, 0.9, (100., 50., 200., 150.)) for k in (0, 0, 0, 0, 1, 2)]
    monkeypatch.setattr(app, "ambil_model", lambda: ModelTiruan(kotak))
    kiri, kanan, teks = app.proses(merah, "Tanpa", 0.25)
    assert tuple(kiri[199, 299]) == (255, 0, 0) and tuple(kanan[199, 299]) == (255, 0, 0)
    assert not np.array_equal(kiri, kanan)
    assert teks == "Gol I: 4 | Gol II: 1 | Gol III: 1 | Gol IV: 0 | Gol V: 0 | Total: 6"


def test_proses_tanpa_kendaraan(merah, monkeypatch):
    monkeypatch.setattr(app, "ambil_model", lambda: ModelTiruan([]))
    *_, teks = app.proses(merah, "Tanpa", 0.25)
    assert teks == ("Tidak ada kendaraan terdeteksi. "
                    "Gol I: 0 | Gol II: 0 | Gol III: 0 | Gol IV: 0 | Gol V: 0 | Total: 0")


def test_model_menerima_foto_yang_sudah_diperbaiki(tmp_path, monkeypatch):
    gelap = simpan(tmp_path, Image.new("RGB", (300, 200), (30, 30, 30)))
    diterima = []

    class Intip(ModelTiruan):
        def predict(self, img, conf, **kw):
            diterima.append((img.mean(), conf))
            return super().predict(img, conf)

    monkeypatch.setattr(app, "ambil_model", lambda: Intip([]))
    kiri, *_ = app.proses(gelap, "Gamma", 0.4)
    assert diterima[0][0] > 60 and diterima[0][1] == 0.4
    assert kiri.mean() == pytest.approx(diterima[0][0])


def test_param_dari_notebook_dipakai(tmp_path, monkeypatch):
    foto = simpan(tmp_path, Image.new("RGB", (300, 200), (30, 30, 30)))
    monkeypatch.setattr(app, "ambil_model", lambda: ModelTiruan([]))
    monkeypatch.setattr(app, "PARAMETER", tmp_path / "p.json")
    bawaan = app.proses(foto, "Gamma", 0.25)[0].mean()
    (tmp_path / "p.json").write_text(json.dumps({"Gamma": {"g": 3.0}}))
    assert app.proses(foto, "Gamma", 0.25)[0].mean() > bawaan


def test_belum_ada_foto():
    with pytest.raises(gr.Error, match="Unggah foto dulu."):
        app.proses(None, "Tanpa", 0.25)


def test_file_rusak_menjadi_pesan(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "ambil_model", lambda: ModelTiruan([]))
    (tmp_path / "a.jpg").write_text("x")
    with pytest.raises(gr.Error, match="File bukan gambar"):
        app.proses(tmp_path / "a.jpg", "Tanpa", 0.25)


def test_model_belum_ada(merah, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL", tmp_path / "best.pt")
    app.ambil_model.cache_clear()
    with pytest.raises(gr.Error, match="Model belum ada. Letakkan best.pt di folder models/."):
        app.proses(merah, "Tanpa", 0.25)


def test_app_bisa_dibuat():
    assert isinstance(app.buat_app(), gr.Blocks)


@pytest.fixture(scope="module")
def klien():
    """Web sungguhan, supaya pemrosesan file oleh Gradio ikut teruji."""
    from gradio_client import Client
    halaman = app.buat_app()
    _, url, _ = halaman.launch(prevent_thread_lock=True, quiet=True)
    yield Client(url, verbose=False)
    halaman.close()


def test_file_bukan_gambar_lewat_web(klien, tmp_path, monkeypatch):
    from gradio_client import handle_file
    monkeypatch.setattr(app, "ambil_model", lambda: ModelTiruan([]))
    (tmp_path / "a.jpg").write_text("bukan gambar")
    with pytest.raises(Exception, match="File bukan gambar yang bisa dibaca"):
        klien.predict(handle_file(str(tmp_path / "a.jpg")), "Tanpa", 0.25, api_name="/proses")


def test_foto_lewat_web(klien, merah, monkeypatch):
    from gradio_client import handle_file
    monkeypatch.setattr(app, "ambil_model", lambda: ModelTiruan([]))
    *_, teks = klien.predict(handle_file(str(merah)), "CLAHE", 0.25, api_name="/proses")
    assert teks.endswith("Total: 0")
