"""Susun file web untuk Hugging Face Spaces. Jalankan: python hosting/siapkan.py"""
import shutil
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
ISI = {
    "app.py": "app.py",
    "src/__init__.py": "src/__init__.py",
    "src/pcd.py": "src/pcd.py",
    "src/data.py": "src/data.py",
    "src/deteksi.py": "src/deteksi.py",
    "models/best.pt": "models/best.pt",
    "models/parameter_pcd.json": "models/parameter_pcd.json",
    "contoh": "contoh",
    "hosting/README.md": "README.md",
    "hosting/requirements.txt": "requirements.txt",
}


def siapkan(tujuan):
    """Salin file yang dibutuhkan Space ke folder `tujuan`."""
    for asal, nama in ISI.items():
        asal, baru = AKAR / asal, Path(tujuan) / nama
        baru.parent.mkdir(parents=True, exist_ok=True)
        if asal.is_dir():
            shutil.copytree(asal, baru, dirs_exist_ok=True)
        else:
            shutil.copy(asal, baru)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else AKAR / "space"
    siapkan(folder)
    print(f"Siap diunggah: {folder}")
