"""Veri kayması testi: klasördeki fotoğrafları TFLite modeliyle işler.

Kullanım:  python rapor/kayma_testi.py [fotoğraf_klasörü]
Fotoğraf adı "kategori_numara.jpg" biçiminde olmalı (ör. karanlik_1.jpg, bulanik_2.jpg,
kalabalik_1.jpg, uzak_3.jpg, normal_1.jpg). Kategori, ilk "_" öncesidir.
Çıktı: rapor/kayma_sonuc/ (özet CSV + her fotoğraf için kenar yan yana görsel + genel ızgara).
Ön işleme telefonla aynıdır: 224x224, RGB, 0-255 float32 (normalizasyon modelin içinde).
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

try:  # iPhone HEIC dosyaları için (isteğe bağlı)
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

KOK = Path(__file__).resolve().parent.parent
MODEL = KOK / "model" / "person_seg.tflite"
GIRIS = Path(sys.argv[1]) if len(sys.argv) > 1 else KOK / "rapor" / "kayma_fotolari"
CIKIS = KOK / "rapor" / "kayma_sonuc"
UZANTI = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
ESIK = 0.5
BOYUT = 224


def maske_uret(yorumlayici, rgb):
    girdi = cv2.resize(rgb, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = yorumlayici.get_input_details()[0]["index"]
    c = yorumlayici.get_output_details()[0]["index"]
    yorumlayici.set_tensor(g, girdi[None])
    yorumlayici.invoke()
    return yorumlayici.get_tensor(c)[0, :, :, 0]


def main():
    dosyalar = sorted(p for p in GIRIS.iterdir() if p.suffix.lower() in UZANTI)
    if not dosyalar:
        sys.exit(f"{GIRIS} içinde fotoğraf yok")
    CIKIS.mkdir(parents=True, exist_ok=True)
    # Klasör adındaki "ı" harfi yüzünden yol yerine bayt içeriği verilir.
    yorum = Interpreter(model_content=MODEL.read_bytes())
    yorum.allocate_tensors()

    satirlar, goruntuler = [], []
    for p in dosyalar:
        try:
            rgb = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        except Exception as e:  # noqa: BLE001
            print(f"atlandı: {p.name} ({e})")
            continue
        olasilik = maske_uret(yorum, rgb)
        maske = olasilik > ESIK
        gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        satirlar.append({
            "dosya": p.name,
            "kategori": p.stem.split("_")[0],
            "insan_orani": round(float(maske.mean()), 4),
            "parlaklik": round(float(gri.mean()), 1),
            "netlik": round(float(cv2.Laplacian(gri, cv2.CV_64F).var()), 1),
            "genislik": rgb.shape[1],
            "yukseklik": rgb.shape[0],
        })
        kucuk = cv2.resize(rgb, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
        kaplama = kucuk.copy()
        kaplama[maske] = (0.45 * kaplama[maske] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
        goruntuler.append((p.name, kaplama, float(maske.mean())))

    with open(CIKIS / "kayma_ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)

    n = len(goruntuler)
    sutun = 5
    sira = (n + sutun - 1) // sutun
    fig, eks = plt.subplots(sira, sutun, figsize=(3.2 * sutun, 3.4 * sira), squeeze=False)
    for ax in eks.ravel():
        ax.axis("off")
    for ax, (ad, resim, oran) in zip(eks.ravel(), goruntuler):
        ax.imshow(resim)
        ax.set_title(f"{ad}\ninsan %{oran * 100:.1f}", fontsize=8)
    fig.suptitle("Veri kayması testi: model tahmini (kırmızı)", fontsize=12)
    fig.tight_layout()
    fig.savefig(CIKIS / "kayma_izgara.png", dpi=130)
    print(f"{n} fotoğraf işlendi -> {CIKIS}")
    for s in satirlar:
        print(s["dosya"], f"insan %{s['insan_orani'] * 100:.1f}", "parlaklık", s["parlaklik"], "netlik", s["netlik"])


if __name__ == "__main__":
    main()
