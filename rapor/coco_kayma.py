"""COCO val2017 ile veri kayması testi (gerçek maskelerle IoU).

1) instances_val2017.json'dan 3 grup seçer (tohum 42): tek_buyuk (1 kişi, alan >= %10),
   kucuk (1-3 kişi, toplam alan < %5), kalabalik (>= 5 kişi). Kalabalık işaretli (iscrowd) görüntüler hariç.
2) Görüntüleri indirir (kayma_coco/goruntu), modeli çalıştırır, görüntü başına IoU hesaplar.
3) Çıktı: rapor/kayma_coco_sonuc.csv, kayma_coco_ozet.csv, kayma_coco_grafik.png, kayma_coco_en_kotu.png

COCO maskeleri çokgendir (kabadır); IoU bu yüzden hafifçe iyimser ya da kötümser olabilir.
"""
import csv
import json
import random
import urllib.request
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ai_edge_litert.interpreter import Interpreter

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "kayma_coco"
GORUNTU = VERI / "goruntu"
RAPOR = KOK / "rapor"
BOYUT = 224
ESIK = 0.5
HER_GRUPTAN = 40
TOHUM = 42
NOT_DEFTERI_IOU = 0.9067


def sec(js):
    kisiler = {}
    kalabalik_isaretli = set()
    for a in js["annotations"]:
        if a["category_id"] != 1:
            continue
        if a["iscrowd"]:
            kalabalik_isaretli.add(a["image_id"])
        else:
            kisiler.setdefault(a["image_id"], []).append(a)
    bilgi = {im["id"]: im for im in js["images"]}
    gruplar = {"tek_buyuk": [], "kucuk": [], "kalabalik": []}
    for iid in sorted(kisiler):
        if iid in kalabalik_isaretli:
            continue
        im = bilgi[iid]
        alan = sum(a["area"] for a in kisiler[iid]) / (im["width"] * im["height"])
        n = len(kisiler[iid])
        if n == 1 and alan >= 0.10:
            gruplar["tek_buyuk"].append(iid)
        elif 1 <= n <= 3 and alan < 0.05:
            gruplar["kucuk"].append(iid)
        elif n >= 5:
            gruplar["kalabalik"].append(iid)
    rng = random.Random(TOHUM)
    return {g: rng.sample(v, HER_GRUPTAN) for g, v in gruplar.items()}, kisiler, bilgi


def gercek_maske(anns, w, h):
    m = np.zeros((BOYUT, BOYUT), np.uint8)
    for a in anns:
        for poli in a["segmentation"]:
            nokta = np.array(poli, np.float32).reshape(-1, 2) * [BOYUT / w, BOYUT / h]
            cv2.fillPoly(m, [np.round(nokta).astype(np.int32)], 1)
    return m.astype(bool)


def indir(im):
    hedef = GORUNTU / f"{im['id']}.jpg"
    if not hedef.exists():
        urllib.request.urlretrieve(im["coco_url"], hedef)
    return hedef


def main():
    js = json.loads((VERI / "ham" / "instances_val2017.json").read_text(encoding="utf-8"))
    secilen, kisiler, bilgi = sec(js)
    GORUNTU.mkdir(exist_ok=True)
    yorum = Interpreter(model_content=(KOK / "model" / "person_seg.tflite").read_bytes())
    yorum.allocate_tensors()
    gi = yorum.get_input_details()[0]["index"]
    ci = yorum.get_output_details()[0]["index"]

    satirlar, goruntuler = [], {}
    for grup, idler in secilen.items():
        for iid in idler:
            im = bilgi[iid]
            yol = indir(im)
            # cv2.imread klasör adındaki "ı" harfinde başarısız olur; bayt okuyup çözülür.
            bgr = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            kucuk = cv2.resize(rgb, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
            yorum.set_tensor(gi, kucuk.astype(np.float32)[None])
            yorum.invoke()
            tahmin = yorum.get_tensor(ci)[0, :, :, 0] > ESIK
            gt = gercek_maske(kisiler[iid], im["width"], im["height"])
            birlesim = (tahmin | gt).sum()
            kesisim = (tahmin & gt).sum()
            gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            satirlar.append({
                "id": iid, "grup": grup, "kisi_sayisi": len(kisiler[iid]),
                "insan_orani": round(float(gt.mean()), 4),
                "iou": round(float(kesisim / birlesim), 4) if birlesim else float("nan"),
                "dice": round(float(2 * kesisim / (tahmin.sum() + gt.sum())), 4) if (tahmin.sum() + gt.sum()) else float("nan"),
                "parlaklik": round(float(gri.mean()), 1),
                "netlik": round(float(cv2.Laplacian(gri, cv2.CV_64F).var()), 1),
            })
            goruntuler[iid] = (kucuk, gt, tahmin)

    with open(RAPOR / "kayma_coco_sonuc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)

    iou = np.array([s["iou"] for s in satirlar])
    ozet = [("tümü", len(satirlar), float(np.nanmean(iou)))]
    for g in secilen:
        v = np.array([s["iou"] for s in satirlar if s["grup"] == g])
        ozet.append((g, len(v), float(np.nanmean(v))))
    for ad, anahtar in (("parlaklık", "parlaklik"), ("netlik", "netlik")):
        deg = np.array([s[anahtar] for s in satirlar])
        k1, k2 = np.quantile(deg, [1 / 3, 2 / 3])
        for etiket, maske in (("düşük", deg <= k1), ("orta", (deg > k1) & (deg <= k2)), ("yüksek", deg > k2)):
            ozet.append((f"{ad} {etiket}", int(maske.sum()), float(np.nanmean(iou[maske]))))
    karanlik = np.array([s["parlaklik"] < 75 for s in satirlar])
    bulanik = np.array([s["netlik"] < 300 for s in satirlar])
    ozet.append(("karanlık (<75)", int(karanlik.sum()), float(np.nanmean(iou[karanlik])) if karanlik.any() else float("nan")))
    ozet.append(("bulanık (netlik<300)", int(bulanik.sum()), float(np.nanmean(iou[bulanik])) if bulanik.any() else float("nan")))
    with open(RAPOR / "kayma_coco_ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["grup", "goruntu", "ort_iou"])
        for s in ozet:
            w.writerow([s[0], s[1], round(s[2], 4)])
    for s in ozet:
        print(f"{s[0]:24s} n={s[1]:3d}  IoU={s[2]:.4f}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ad = [s[0] for s in ozet]
    dg = [s[2] for s in ozet]
    ax.barh(ad[::-1], dg[::-1], color="#4C8DFF")
    ax.axvline(NOT_DEFTERI_IOU, color="#E45756", ls="--", label=f"Pexels test IoU {NOT_DEFTERI_IOU}")
    ax.set_xlabel("Ortalama IoU"); ax.set_title("COCO val2017 (veri kayması): gruplara göre IoU"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(RAPOR / "kayma_coco_grafik.png", dpi=140)

    en_kotu = sorted(satirlar, key=lambda s: s["iou"])[:5]
    fig, eks = plt.subplots(3, 5, figsize=(15, 9.5))
    for j, s in enumerate(en_kotu):
        kucuk, gt, tahmin = goruntuler[s["id"]]
        eks[0, j].imshow(kucuk); eks[0, j].set_title(f"IoU {s['iou']:.2f} | {s['grup']}", fontsize=9)
        eks[1, j].imshow(kucuk); eks[1, j].imshow(np.ma.masked_where(~gt, gt), alpha=0.55, cmap="Greens")
        eks[2, j].imshow(kucuk); eks[2, j].imshow(np.ma.masked_where(~tahmin, tahmin), alpha=0.55, cmap="Reds")
    for i, ad_ in enumerate(["Görüntü", "Gerçek maske (COCO)", "U-Net tahmini"]):
        eks[i, 0].set_ylabel(ad_)
    for a in eks.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("COCO: en başarısız 5 görüntü", fontsize=13)
    fig.tight_layout(); fig.savefig(RAPOR / "kayma_coco_en_kotu.png", dpi=120)


if __name__ == "__main__":
    main()
