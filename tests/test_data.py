import pytest
import yaml

from src.data import NAMA_GOLONGAN, buat_yaml, cari_dataset, hitung_kelas
from tests.buat_data import buat


def test_zip_terbungkus(tmp_path):
    akar = buat(tmp_path / "a" / "b", n=(1, 1, 1))
    assert cari_dataset(tmp_path) == akar


def test_dataset_di_folder_itu_sendiri(tmp_path):
    akar = buat(tmp_path / "d", n=(1, 1, 1))
    assert cari_dataset(akar) == akar


def test_dataset_tidak_ada(tmp_path):
    with pytest.raises(FileNotFoundError):
        cari_dataset(tmp_path)


def test_file_tanpa_gambar_diabaikan(tmp_path):
    akar = buat(tmp_path / "d", n=(10, 5, 5))
    tabel = hitung_kelas(akar)
    assert list(tabel.index) == NAMA_GOLONGAN
    assert tabel["train"].tolist() == [4] * 5
    assert tabel["val"].tolist() == [2] * 5
    assert tabel["test"].tolist() == [2] * 5


def test_hitung_mengikuti_urutan(tmp_path):
    akar = buat(tmp_path / "d", n=(1, 1, 1))  # tiap gambar: ID 0 dan 1
    tabel = hitung_kelas(akar, urutan=NAMA_GOLONGAN[::-1])
    assert tabel["train"].to_dict() == {
        "Gol I": 0, "Gol II": 0, "Gol III": 0, "Gol IV": 1, "Gol V": 1}


def test_id_di_luar_rentang(tmp_path):
    akar = buat(tmp_path / "d", n=(1, 1, 1))
    (akar / "train/labels/000001.txt").write_text("5 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match="000001.txt"):
        hitung_kelas(akar)


def test_yaml_urutan(tmp_path):
    akar = buat(tmp_path / "d", n=(1, 1, 1))
    isi = yaml.safe_load(buat_yaml(akar, tmp_path / "x.yaml", NAMA_GOLONGAN[::-1]).read_text())
    assert isi["names"][0] == "Gol V" and isi["names"][4] == "Gol I"
    assert isi["path"] == str(akar) and isi["test"] == "test/images"


def test_yaml_urutan_ganda_ditolak(tmp_path):
    with pytest.raises(ValueError):
        buat_yaml(tmp_path, tmp_path / "x.yaml", ["Gol I"] * 5)
