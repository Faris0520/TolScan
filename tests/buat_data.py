"""Dataset tiruan kecil dengan struktur InaTRC, untuk pengujian."""
from pathlib import Path

import cv2
import numpy as np

WARNA_KELAS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]


def buat(folder, n=(40, 10, 10), ukuran=320):
    """Tiap gambar berisi 2 kotak; warna kotak menentukan ID kelas 0-4."""
    folder = Path(folder)
    rng = np.random.default_rng(0)
    nomor = 0
    for split, jumlah in zip(("train", "val", "test"), n):
        (folder / split / "images").mkdir(parents=True)
        (folder / split / "labels").mkdir(parents=True)
        for i in range(jumlah):
            nomor += 1
            img = rng.integers(90, 130, (ukuran, ukuran, 3)).astype(np.uint8)
            baris = []
            for sisi in range(2):
                kelas = (2 * i + sisi) % 5
                w, h = rng.integers(ukuran // 5, ukuran // 3, 2)
                x = int(rng.integers(5, ukuran // 2 - w - 2)) + sisi * ukuran // 2
                y = int(rng.integers(5, ukuran - h - 5))
                cv2.rectangle(img, (x, y), (int(x + w), int(y + h)), WARNA_KELAS[kelas], -1)
                baris.append(f"{kelas} {(x + w / 2) / ukuran:.6f} {(y + h / 2) / ukuran:.6f} "
                             f"{w / ukuran:.6f} {h / ukuran:.6f}")
            cv2.imwrite(str(folder / split / "images" / f"{nomor:06d}.jpg"), img)
            (folder / split / "labels" / f"{nomor:06d}.txt").write_text("\n".join(baris) + "\n")
    for split in ("val", "test"):  # InaTRC juga punya satu .txt tanpa gambar
        (folder / split / "labels" / "classes.txt").write_text("a\nb\nc\nd\ne\n")
    return folder
