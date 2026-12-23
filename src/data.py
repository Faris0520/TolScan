"""Menemukan dataset InaTRC, menghitung isinya, dan membuat data.yaml untuk YOLO."""
from pathlib import Path

import pandas as pd
import yaml

NAMA_GOLONGAN = ["Gol I", "Gol II", "Gol III", "Gol IV", "Gol V"]
SPLIT = ("train", "val", "test")


def cari_dataset(folder):
    """Folder yang memuat train/images, val/images, dan test/images (kedalaman <= 3)."""
    folder = Path(folder)
    for pola in ("", "*/", "*/*/", "*/*/*/"):
        for train in sorted(folder.glob(pola + "train/images")):
            akar = train.parent.parent
            if all((akar / s / "images").is_dir() for s in SPLIT):
                return akar
    raise FileNotFoundError(
        f"Dataset tidak ditemukan di {folder}. Harus ada folder train, val, dan test "
        "yang masing-masing berisi images dan labels.")


def pasangan(root, split):
    """Daftar (gambar, label) terurut. Label tanpa gambar tidak ikut."""
    root = Path(root)
    return [(g, root / split / "labels" / f"{g.stem}.txt")
            for g in sorted((root / split / "images").iterdir()) if g.is_file()]


def periksa_urutan(urutan):
    if sorted(urutan) != sorted(NAMA_GOLONGAN):
        raise ValueError(f"Urutan harus memuat kelima golongan tepat satu kali: {urutan}")


def hitung_kelas(root, urutan=NAMA_GOLONGAN):
    """Jumlah kendaraan per golongan (baris) dan per split (kolom)."""
    periksa_urutan(urutan)
    tabel = pd.DataFrame(0, index=NAMA_GOLONGAN, columns=list(SPLIT))
    for split in SPLIT:
        for _, label in pasangan(root, split):
            if not label.exists():
                continue
            for baris in label.read_text().splitlines():
                if not baris.strip():
                    continue
                kelas = baris.split()[0]
                if kelas not in {"0", "1", "2", "3", "4"}:
                    raise ValueError(f"ID kelas {kelas} di {label} di luar rentang 0-4")
                tabel.loc[urutan[int(kelas)], split] += 1
    return tabel


def buat_yaml(root, keluaran, urutan=NAMA_GOLONGAN):
    """Tulis data.yaml. `urutan[i]` adalah nama golongan untuk ID kelas i."""
    periksa_urutan(urutan)
    isi = {"path": str(Path(root).resolve()), "names": dict(enumerate(urutan)),
           **{s: f"{s}/images" for s in SPLIT}}
    keluaran = Path(keluaran)
    keluaran.write_text(yaml.safe_dump(isi, sort_keys=False))
    return keluaran
