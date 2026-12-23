"""Uji untuk Hugging Face Spaces. Mode ZeroGPU asli dinyalakan di proses terpisah,
karena paket `spaces` mengubah cara kerja torch."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

AKAR = Path(__file__).parent.parent
perlu_cuda = pytest.mark.skipif(torch.version.cuda is None, reason="ZeroGPU perlu torch versi CUDA")
perlu_model = pytest.mark.skipif(not (AKAR / "models/best.pt").exists(), reason="model belum ada")


def jalankan(kode, folder=AKAR, zerogpu=True):
    lingkungan = os.environ | {"GRADIO_ANALYTICS_ENABLED": "False"}
    if zerogpu:
        lingkungan |= {"SPACES_ZERO_GPU": "true", "SPACES_ZERO_DEVICE_API_URL": "http://127.0.0.1:9"}
    r = subprocess.run([sys.executable, "-c", kode], cwd=folder, env=lingkungan,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout.strip().splitlines()[-1]


@perlu_cuda
def test_deteksi_meminta_gpu_di_spaces():
    assert jalankan("import app; print(hasattr(app.cari_kendaraan, 'zerogpu'))") == "True"


@perlu_cuda
@perlu_model
def test_model_ditaruh_di_gpu_di_spaces():
    # Tanpa ini ZeroGPU menyalin model ke GPU pada setiap permintaan.
    kode = "import app; print({p.device.type for p in app.ambil_model().model.parameters()})"
    assert jalankan(kode) == "{'cuda'}"


@perlu_model
def test_model_tetap_di_cpu_tanpa_gpu():
    kode = ("import app, torch; ada = torch.cuda.is_available(); "
            "print(ada or {p.device.type for p in app.ambil_model().model.parameters()} == {'cpu'})")
    assert jalankan(kode, zerogpu=False) == "True"


@perlu_model
def test_paket_space_bisa_jalan_sendiri(tmp_path):
    from hosting.siapkan import siapkan
    siapkan(tmp_path / "space")
    kode = "import app; print(app.proses('contoh/000012.jpg', 'Tanpa', 0.25)[2])"
    assert jalankan(kode, tmp_path / "space", zerogpu=False).startswith("Gol I: ")


def test_paket_space_memakai_readme_dan_pustaka_untuk_space(tmp_path):
    from hosting.siapkan import siapkan
    siapkan(tmp_path / "space")
    assert (tmp_path / "space/README.md").read_text(encoding="utf-8").startswith("---\ntitle:")
    assert "pytest" not in (tmp_path / "space/requirements.txt").read_text()


@perlu_model
@pytest.mark.parametrize("zerogpu", [pytest.param(True, marks=perlu_cuda), False])
def test_pindah_ke_cpu_saat_jatah_gpu_habis(zerogpu):
    kode = """
import app
from spaces.zero import ZeroGPUQuotaExceeded

def habis(*_):
    raise ZeroGPUQuotaExceeded("jatah habis")

app.cari_kendaraan = habis
print(app.proses("contoh/000012.jpg", "Tanpa", 0.25)[2])
"""
    assert jalankan(kode, zerogpu=zerogpu).endswith("Total: 12")
