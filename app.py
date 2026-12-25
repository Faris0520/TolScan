"""Web deteksi golongan kendaraan tol. Jalankan: python app.py"""
from functools import lru_cache
from pathlib import Path

import spaces  # untuk GPU Hugging Face; harus diimpor sebelum torch
import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from spaces.zero import ZeroGPUException

from src.deteksi import deteksi, gambar_kotak, hitung, muat_model
from src.pcd import PERBAIKAN, muat_param, perbaiki

AKAR = Path(__file__).parent
MODEL = AKAR / "models" / "best.pt"
PARAMETER = AKAR / "models" / "parameter_pcd.json"
CONTOH = AKAR / "contoh"
SISI_MAKS = 1280  # foto HP dikecilkan agar filter bekerja pada skala yang wajar


@lru_cache(maxsize=1)
def ambil_model():
    model = muat_model(MODEL)
    if torch.cuda.is_available():
        model.to("cuda")
    return model


@spaces.GPU(duration=20)  # detik; di luar Hugging Face baris ini tidak berpengaruh
def cari_kendaraan(foto, batas):
    return deteksi(ambil_model(), foto, batas)


@lru_cache(maxsize=1)
def ambil_model_cpu():
    return muat_model(MODEL).to("cpu")


def galat(pesan):
    return gr.Error(pesan, title="Perhatian", print_exception=False)


def baca_foto(path):
    """Baca foto menjadi BGR, tegak sesuai EXIF, sisi terpanjang maksimal SISI_MAKS."""
    try:
        with Image.open(path) as foto:
            foto = ImageOps.exif_transpose(foto).convert("RGB")
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError("File bukan gambar yang bisa dibaca") from e
    foto.thumbnail((SISI_MAKS, SISI_MAKS), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(foto), cv2.COLOR_RGB2BGR)


def proses(path, nama, batas):
    """Foto yang diproses (RGB), hasil deteksi (RGB), dan ringkasan jumlah."""
    if path is None:
        raise galat("Unggah foto dulu.")
    try:
        ambil_model()
    except FileNotFoundError:
        raise galat("Model belum ada. Letakkan best.pt di folder models/.")
    except ValueError as e:
        raise galat(str(e))
    try:
        foto = baca_foto(path)
    except ValueError as e:
        raise galat(str(e))

    foto = perbaiki(foto, nama, muat_param(PARAMETER))
    try:
        daftar = cari_kendaraan(foto, batas)
    except ZeroGPUException as e:  # misalnya jatah GPU pengunjung habis
        print(f"Pindah ke CPU: {e}", flush=True)
        daftar = deteksi(ambil_model_cpu(), foto, batas)
    ringkasan = " | ".join(f"{g}: {n}" for g, n in hitung(daftar).items())
    ringkasan += f" | Total: {len(daftar)}"
    if not daftar:
        ringkasan = "Tidak ada kendaraan terdeteksi. " + ringkasan
    hasil = gambar_kotak(foto, daftar)
    return (cv2.cvtColor(foto, cv2.COLOR_BGR2RGB), cv2.cvtColor(hasil, cv2.COLOR_BGR2RGB),
            ringkasan)


def buat_app():
    with gr.Blocks(title="TolScan: Deteksi Golongan Kendaraan Tol") as halaman:
        gr.Markdown("# TolScan: Deteksi Golongan Kendaraan Tol\n"
                    "Unggah foto jalan tol untuk menghitung kendaraan per golongan.")
        with gr.Row():
            unggah = gr.Image(type="filepath", sources=["upload"], label="Unggah foto", height=260)
            # Berikan file apa adanya ke proses(), supaya file rusak mendapat pesan yang jelas.
            unggah.preprocess = lambda berkas: berkas.path if berkas else None
            with gr.Column():
                perbaikan = gr.Radio(PERBAIKAN, value="Tanpa", label="Perbaikan citra")
                batas = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Batas keyakinan")
                tombol = gr.Button("Deteksi", variant="primary")
        ringkasan = gr.Textbox(label="Jumlah per golongan", interactive=False)
        with gr.Row():
            kiri = gr.Image(label="Foto yang diproses", interactive=False, format="jpeg")
            kanan = gr.Image(label="Hasil deteksi", interactive=False, format="jpeg")
        contoh = sorted(str(f) for f in CONTOH.glob("*.jpg"))
        if contoh:
            gr.Examples(contoh, unggah, label="Contoh foto")
        gr.Markdown("Gol I: sedan, SUV, pickup, minibus, bus. Gol II, III, dan IV: truk 2, 3, "
                    "dan 4 gandar. Gol V: truk 5 gandar atau lebih.")
        tombol.click(proses, [unggah, perbaikan, batas], [kiri, kanan, ringkasan])
    return halaman


if __name__ == "__main__":
    if MODEL.exists():
        ambil_model()  # dimuat di awal, syarat GPU Hugging Face
    buat_app().launch()
