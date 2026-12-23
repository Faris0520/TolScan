import shutil
import zipfile
from pathlib import Path

import nbformat
import pandas as pd
import pytest
from nbclient import NotebookClient

from src.pcd import PARAM_BAWAAN, muat_param
from tests.buat_data import buat

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "uas_pcd.ipynb"


def test_notebook_tersimpan_tanpa_keluaran():
    nb = nbformat.read(NOTEBOOK, 4)
    assert not any(c.get("outputs") for c in nb.cells)


@pytest.fixture(scope="module")
def keluaran(tmp_path_factory):
    t = tmp_path_factory.mktemp("notebook")
    buat(t / "isi" / "InaTRC", n=(10, 5, 5))
    shutil.make_archive(str(t / "dataset"), "zip", t / "isi")
    with pytest.MonkeyPatch.context() as m:
        for kunci, nilai in {"ZIP_DATASET": t / "dataset.zip", "KELUARAN": t / "keluaran",
                             "KERJA": t / "kerja", "EPOCH": 1, "UKURAN": 160,
                             "BOBOT": "yolo11n.yaml"}.items():
            m.setenv(f"UAS_{kunci}", str(nilai))
        nb = nbformat.read(NOTEBOOK, 4)
        NotebookClient(nb, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    return t / "keluaran"


def test_hasil_percobaan_lengkap(keluaran):
    assert len(pd.read_csv(keluaran / "hasil/percobaan.csv")) == 20
    assert len(pd.read_csv(keluaran / "hasil/per_golongan.csv")) == 100


def test_parameter_bisa_dibaca_web(keluaran):
    assert set(muat_param(keluaran / "models/parameter_pcd.json")) == set(PARAM_BAWAAN)


def test_zip_untuk_repo(keluaran):
    isi = set(zipfile.ZipFile(keluaran / "untuk_repo.zip").namelist())
    assert {"models/best.pt", "models/parameter_pcd.json", "hasil/percobaan.csv",
            "hasil/per_golongan.csv", "hasil/confusion_matrix.png",
            "hasil/peta_map50.png"} <= isi
    assert len([n for n in isi if n.startswith("contoh/") and n.endswith(".jpg")]) == 5
