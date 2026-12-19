# %% [markdown]
# # Derin Öğrenme ile İnsan Segmentasyonu
# Görev: ikili semantik segmentasyon (insan / arka plan). Model: MobileNetV2 kodlayıcılı U-Net.
# Çıktı: `person_seg.tflite` (iPhone uygulamasında cihaz üzerinde çalışır) ve rapor çıktıları.
#
# **Nasıl çalıştırılır:** sağ panelde "Add Input" ile
# *Supervise.ly Filtered Segmentation Person Dataset* eklenir, Accelerator = GPU, Internet = On.
# `HIZLI = True` iken 2 epoch'luk hızlı model üretilir (telefon denemesi için, test kümesine dokunmaz).
# Tam eğitim için `HIZLI = False` yapılıp "Save Version → Save & Run All" kullanılır.

# %%
import os, sys, json, time, shutil, random, platform, subprocess, warnings
from pathlib import Path
import numpy as np
import cv2

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
try:
    import albumentations as A
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "albumentations"], check=True)
    import albumentations as A

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

IMG_SIZE = 224
SEED = 42
THRESHOLD = 0.5
BATCH = 16

HIZLI = True          # True: hızlı model (2 epoch). Tam eğitim için False yap.
SENTETIK = os.environ.get("SENTETIK") == "1"   # yerel duman testi: yapay veri
if "HIZLI" in os.environ:
    HIZLI = os.environ["HIZLI"] == "1"

IN_KAGGLE = Path("/kaggle/input").exists() and not SENTETIK
OUT = Path("/kaggle/working/ciktilar") if IN_KAGGLE else Path(os.environ.get("CIKTI", "ciktilar_yerel"))
OUT.mkdir(parents=True, exist_ok=True)
GECICI = OUT.parent / "gecici"          # zip'e girmeyen ara dosyalar (SavedModel, ağırlıklar)
GECICI.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": False, "font.size": 10})


def kaydet(ad: str) -> None:
    """Şekli ciktilar klasörüne yazar ve gösterir."""
    plt.tight_layout()
    plt.savefig(OUT / ad, dpi=130, bbox_inches="tight")
    plt.show()
    plt.close("all")


print("Kaggle:", IN_KAGGLE, "| sentetik:", SENTETIK, "| hızlı:", HIZLI, "| çıktı:", OUT)

# %% [markdown]
# ## 1. Veri işlevleri
# Veri bulma, yükleme, kopya tespiti (dHash) ve sızıntısız bölme. İşlevlerin denetimi bir sonraki bölümdedir.

# %%
UZANTILAR = {".png", ".jpg", ".jpeg"}


def veri_olustur_sentetik(kok, n=40, seed=SEED):
    """Yerel duman testi için yapay görüntü ve maske üretir (Kaggle'da kullanılmaz)."""
    kok = Path(kok)
    (kok / "images").mkdir(parents=True, exist_ok=True)
    (kok / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    for i in range(n):
        h, w = int(rng.randint(240, 400)), int(rng.randint(240, 400))
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.zeros((h, w, 3), np.float32) + rng.randint(0, 256, 3)
        img += (xx / w)[..., None] * rng.randint(-80, 80, 3)
        img += rng.normal(0, 12, (h, w, 3))
        mask = np.zeros((h, w), np.uint8)
        cx, cy = int(rng.randint(w // 3, 2 * w // 3)), int(rng.randint(h // 2 - 20, h // 2 + 20))
        cv2.ellipse(mask, (cx, cy), (int(w * 0.18), int(h * 0.32)), 0, 0, 360, 255, -1)
        cv2.circle(mask, (cx, cy - int(h * 0.38)), int(w * 0.08), 255, -1)
        ten = rng.randint(100, 220, 3)
        img[mask > 0] = ten + rng.normal(0, 8, (int((mask > 0).sum()), 3))
        cv2.imwrite(str(kok / "images" / f"sentetik_{i:03d}.png"), np.clip(img, 0, 255).astype(np.uint8))
        cv2.imwrite(str(kok / "masks" / f"sentetik_{i:03d}.png"), mask)
    return kok


def find_pairs(root):
    """`images` ve `masks` klasörlerindeki aynı adlı dosyaları eşler. `collages` yok sayılır."""
    imgs, masks = {}, {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in UZANTILAR:
            continue
        if p.parent.name == "images":
            imgs[p.stem] = p
        elif p.parent.name == "masks":
            masks[p.stem] = p
    return [(str(imgs[k]), str(masks[k])) for k in sorted(set(imgs) & set(masks))]


def load_pair(img_path, mask_path, size=IMG_SIZE):
    """(RGB uint8 size×size×3, maske uint8 size×size {0,1}, özgün (genişlik, yükseklik, PIL kipi))."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert bgr is not None and m is not None, (img_path, mask_path)
    with Image.open(img_path) as im:
        w, h, mod = im.size[0], im.size[1], im.mode
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    m = (m > 127) if m.max() > 1 else (m > 0)
    return rgb, m.astype(np.uint8), (w, h, mod)


def dhash(rgb, boyut=8):
    """64 bitlik fark özeti: görsel olarak çok benzeyen görüntülerin özeti de benzer."""
    gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kucuk = cv2.resize(gri, (boyut + 1, boyut), interpolation=cv2.INTER_AREA).astype(np.int16)
    bitler = (kucuk[:, 1:] > kucuk[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bitler), 2)


def kopya_gruplari(ozetler, esik=4):
    """Hamming uzaklığı `esik` veya altındaki görüntüleri aynı gruba koyar (birleştirme-bulma)."""
    n = len(ozetler)
    ata = list(range(n))

    def bul(a):
        while ata[a] != a:
            ata[a] = ata[ata[a]]
            a = ata[a]
        return a

    h = np.array(ozetler, dtype=np.uint64)
    for i in range(n - 1):
        fark = np.bitwise_xor(h[i], h[i + 1:])
        uzaklik = np.unpackbits(fark.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for j in np.nonzero(uzaklik <= esik)[0]:
            ra, rb = bul(i), bul(i + 1 + int(j))
            if ra != rb:
                ata[rb] = ra
    return np.array([bul(i) for i in range(n)])


def grup_bol(grup_idleri, oranlar=(0.70, 0.15, 0.15), tohum=SEED):
    """Grupları bütün halinde train/val/test'e dağıtır; aynı grup iki kümeye girmez."""
    grup_idleri = np.asarray(grup_idleri)
    adlar = ["train", "val", "test"]
    n = len(grup_idleri)
    hedef = {a: int(round(n * o)) for a, o in zip(adlar, oranlar)}
    sayac = {a: 0 for a in adlar}
    kova = {a: [] for a in adlar}
    gruplar = np.unique(grup_idleri)
    np.random.RandomState(tohum).shuffle(gruplar)
    for g in gruplar:
        boyut = int((grup_idleri == g).sum())
        a = max(adlar, key=lambda k: hedef[k] - sayac[k])
        kova[a].append(g)
        sayac[a] += boyut
    return {a: np.nonzero(np.isin(grup_idleri, kova[a]))[0] for a in adlar}


# %% [markdown]
# ### Denetimler (bu hücreler işlevlerden önce yazıldı; yanlış çalışırsa notebook durur)

# %%
# dHash ve kopya grupları
_rng = np.random.RandomState(0)
_a = _rng.randint(0, 256, (224, 224, 3), dtype=np.uint8)
_b = _rng.randint(0, 256, (224, 224, 3), dtype=np.uint8)
assert dhash(_a) == dhash(_a.copy())
assert bin(dhash(_a) ^ dhash(_b)).count("1") > 4
_g = kopya_gruplari([dhash(_a), dhash(_a), dhash(_b)])
assert _g[0] == _g[1] and _g[0] != _g[2]

# Grup bazlı bölme: oran ve sızıntı
_gid = np.arange(100)
_s = grup_bol(_gid)
assert sorted(np.concatenate(list(_s.values())).tolist()) == list(range(100))
assert abs(len(_s["train"]) - 70) <= 2 and abs(len(_s["val"]) - 15) <= 2 and abs(len(_s["test"]) - 15) <= 2
_gid2 = np.repeat(np.arange(20), 5)
_s2 = grup_bol(_gid2)
for _k1, _k2 in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not (set(_gid2[_s2[_k1]]) & set(_gid2[_s2[_k2]])), (_k1, _k2)

# Veri bulma ve yükleme (yapay veriyle)
_veri = veri_olustur_sentetik(OUT / "sentetik_denetim", n=6)
_cift = find_pairs(_veri)
assert len(_cift) == 6
_x, _y, _hw = load_pair(*_cift[0])
assert _x.shape == (224, 224, 3) and _x.dtype == np.uint8
assert _y.shape == (224, 224) and set(np.unique(_y).tolist()) <= {0, 1}
assert 0.05 < _y.mean() < 0.8
print("Denetimler geçti")

# %% [markdown]
# ## 2. Veri setini yükle ve tanıt
# **Kaynak:** Kaggle, *Supervise.ly Filtered Segmentation Person Dataset* (Supervisely Persons'tan düşük kaliteli
# etiketler ayıklanmış). Görüntüler Pexels fotoğraflarıdır; etiket türü: her görüntü için ikili insan maskesi.
# **Lisans / etik:** ticari olmayan kullanım (Attribution-NonCommercial); veri seti paylaşılmaz, kaynak gösterilir.
# Görüntülerdeki kişiler için ek veri toplanmadı; demoda yalnızca kendi veya izinli fotoğraflar kullanılır.

# %%
if SENTETIK:
    VERI_KOKU = veri_olustur_sentetik(OUT / "sentetik_veri", n=40)
else:
    VERI_KOKU = Path("/kaggle/input")
pairs = find_pairs(VERI_KOKU)
assert pairs, "Görüntü bulunamadı: sağ panelden 'Add Input' ile veri setini ekle."

t0 = time.time()
X = np.zeros((len(pairs), IMG_SIZE, IMG_SIZE, 3), np.uint8)
Y = np.zeros((len(pairs), IMG_SIZE, IMG_SIZE), np.uint8)
ORIG = []
for i, (ip, mp) in enumerate(pairs):
    X[i], Y[i], bilgi = load_pair(ip, mp)
    ORIG.append(bilgi)
    if (i + 1) % 500 == 0:
        print(f"{i + 1}/{len(pairs)} yüklendi")
print(f"Yükleme: {time.time() - t0:.1f} sn | X: {X.shape} {X.dtype} | bellek ≈ {X.nbytes / 1e6:.0f} MB")

# %%
orig_df = pd.DataFrame(ORIG, columns=["genislik", "yukseklik", "mod"])
insan_orani = Y.reshape(len(Y), -1).mean(axis=1)
ham_maske = cv2.imread(pairs[0][1], cv2.IMREAD_GRAYSCALE)


def exif_kamera_var_mi(yol):
    try:
        with Image.open(yol) as im:
            ex = im.getexif()
        return any(k in ex for k in (271, 272))   # 271: Make, 272: Model
    except Exception:
        return False


exif_say = sum(exif_kamera_var_mi(p[0]) for p in pairs[:300])
ozet_df = pd.DataFrame([
    ("gorsel_sayisi", len(pairs)),
    ("dosya_bicimleri", ", ".join(sorted({Path(p[0]).suffix.lower() for p in pairs}))),
    ("renk_kipi", ", ".join(f"{k}: {v}" for k, v in orig_df["mod"].value_counts().items())),
    ("genislik_min_medyan_maks", f"{orig_df.genislik.min()} / {int(orig_df.genislik.median())} / {orig_df.genislik.max()}"),
    ("yukseklik_min_medyan_maks", f"{orig_df.yukseklik.min()} / {int(orig_df.yukseklik.median())} / {orig_df.yukseklik.max()}"),
    ("model_girisi", f"{IMG_SIZE}x{IMG_SIZE}x3 (RGB)"),
    ("maske_etiket_turu", "ikili maske, ham değerler: " + str(np.unique(ham_maske).tolist())),
    ("insan_piksel_orani_ortalama", round(float(insan_orani.mean()), 4)),
    ("insan_piksel_orani_min_maks", f"{insan_orani.min():.3f} / {insan_orani.max():.3f}"),
    ("sinif_dagilimi_insan_arka_plan", f"%{100 * Y.mean():.1f} / %{100 * (1 - Y.mean()):.1f}"),
    ("exif_kamera_bilgisi_olan_ilk300", exif_say),
], columns=["olcut", "deger"])
ozet_df.to_csv(OUT / "veri_ozeti.csv", index=False)
print(ozet_df.to_string(index=False))


def kaplama(rgb, maske, renk=(255, 0, 0), alfa=0.45):
    """Maskeyi görüntünün üzerine yarı saydam renkle bindirir."""
    cikti = rgb.astype(np.float32).copy()
    m = maske.astype(bool)
    cikti[m] = (1 - alfa) * cikti[m] + alfa * np.array(renk, np.float32)
    return cikti.astype(np.uint8)


ornek = np.random.RandomState(SEED).choice(len(X), 8, replace=False)
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for k, i in enumerate(ornek):
    ax[0, k].imshow(X[i]); ax[0, k].set_title(f"#{i}", fontsize=8)
    ax[1, k].imshow(kaplama(X[i], Y[i]))
    ax[0, k].axis("off"); ax[1, k].axis("off")
ax[0, 0].text(-0.1, 0.5, "Görüntü", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
ax[1, 0].text(-0.1, 0.5, "Maske", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
fig.suptitle("Veri setinden örnek görüntüler (üst) ve insan maskeleri (alt)")
kaydet("ornekler.png")

# %% [markdown]
# ## 3. Elde etme koşulları ve veri kalitesi
# Kamera/sensör bilgisi (EXIF) çoğu dosyada yoktur; görüntüler stok fotoğraf sitesinden geldiği için
# kamera, ışık ve pozlama koşulları **bilinmiyor** ve çeşitlidir. Kalite, modelin gördüğü 224×224 görüntülerden
# ölçülür: parlaklık (gri ortalama), netlik (Laplacian varyansı: düşük = bulanık) ve aşırı pozlama oranı.

# %%
gri = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in X])
kalite = pd.DataFrame({
    "dosya": [Path(p[0]).name for p in pairs],
    "parlaklik": gri.reshape(len(X), -1).mean(axis=1),
    "netlik": [cv2.Laplacian(g, cv2.CV_64F).var() for g in gri],
    "cok_karanlik_oran": (gri <= 10).reshape(len(X), -1).mean(axis=1),
    "cok_parlak_oran": (gri >= 245).reshape(len(X), -1).mean(axis=1),
    "insan_orani": insan_orani,
    "genislik": orig_df.genislik.values,
    "yukseklik": orig_df.yukseklik.values,
})
kalite.to_csv(OUT / "kalite.csv", index=False)
print(kalite[["parlaklik", "netlik", "cok_karanlik_oran", "cok_parlak_oran"]].describe().round(2).to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].hist(kalite.parlaklik, bins=30, color="#4C78A8"); ax[0].set_xlabel("Gri ortalama (0-255)"); ax[0].set_ylabel("Görüntü sayısı"); ax[0].set_title("Parlaklık dağılımı")
ax[1].hist(np.log10(kalite.netlik + 1), bins=30, color="#F58518"); ax[1].set_xlabel("log10(Laplacian varyansı + 1)"); ax[1].set_ylabel("Görüntü sayısı"); ax[1].set_title("Netlik dağılımı (düşük = bulanık)")
ax[2].hist(100 * kalite.insan_orani, bins=30, color="#54A24B"); ax[2].set_xlabel("İnsan pikselleri (%)"); ax[2].set_ylabel("Görüntü sayısı"); ax[2].set_title("Karedeki insan alanı")
kaydet("kalite_dagilim.png")

siralar = {
    "En karanlık": np.argsort(kalite.parlaklik.values)[:4],
    "En parlak": np.argsort(-kalite.parlaklik.values)[:4],
    "En bulanık": np.argsort(kalite.netlik.values)[:4],
}
fig, ax = plt.subplots(3, 4, figsize=(12, 9.2))
for r, (ad, idx) in enumerate(siralar.items()):
    for c, i in enumerate(idx):
        ax[r, c].imshow(X[i]); ax[r, c].axis("off")
        ax[r, c].set_title(f"{ad}: parlaklık {kalite.parlaklik[i]:.0f}, netlik {kalite.netlik[i]:.0f}", fontsize=8)
kaydet("kalite_ornekleri.png")

# %% [markdown]
# ## 4. Ön işleme
# Nihai akış: görüntüyü 224×224'e boyutlandır (`INTER_AREA`; maske `INTER_NEAREST`), BGR → RGB çevir, maskeyi 0/1 yap.
# Normalizasyon (`x / 127.5 - 1`) **modelin ilk katmanındadır**, telefon ayrıca normalizasyon yapmaz.
# Aşağıda CLAHE (histogram eşitleme) ve Gauss filtresi denenir; nihai akışta kullanılmazlar: model ham renkle
# eğitilir ve telefonda aynı işlemi bire bir eşleştirmek hata kaynağı olur; CLAHE ayrıca renkleri değiştirir.

# %%
def clahe_uygula(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


deneme = [int(np.argsort(kalite.parlaklik.values)[0]), int(np.argsort(-kalite.parlaklik.values)[0]), int(ornek[0])]
fig, ax = plt.subplots(3, 4, figsize=(12, 9))
for r, i in enumerate(deneme):
    gorunumler = [("Özgün", X[i]), ("CLAHE", clahe_uygula(X[i])), ("Gauss 5×5", cv2.GaussianBlur(X[i], (5, 5), 0))]
    for c, (ad, im) in enumerate(gorunumler):
        ax[r, c].imshow(im); ax[r, c].set_title(ad, fontsize=9); ax[r, c].axis("off")
    ax[r, 3].hist(cv2.cvtColor(X[i], cv2.COLOR_RGB2GRAY).ravel(), bins=32, color="#4C78A8", alpha=0.6, label="özgün")
    ax[r, 3].hist(cv2.cvtColor(clahe_uygula(X[i]), cv2.COLOR_RGB2GRAY).ravel(), bins=32, color="#E45756", alpha=0.6, label="CLAHE")
    ax[r, 3].set_xlabel("Gri değer"); ax[r, 3].set_ylabel("Piksel sayısı"); ax[r, 3].legend(fontsize=7)
fig.suptitle("Ön işleme denemesi: histogram eşitleme (CLAHE) ve Gauss filtresi")
kaydet("on_isleme_denemesi.png")

# %% [markdown]
# ## 5. Sızıntısız bölme
# Çok benzer görüntüler (aynı çekim serisi) hem eğitimde hem testte olursa sonuç olduğundan iyi görünür.
# Her görüntünün dHash özeti çıkarılır, benzerler aynı gruba konur ve **gruplar bütün halinde**
# %70 eğitim / %15 doğrulama / %15 test kümesine dağıtılır (tohum 42).

# %%
grup = kopya_gruplari([dhash(x) for x in X])
uye_sayisi = np.bincount(grup)[np.unique(grup)]
print(f"{len(np.unique(grup))} grup / {len(X)} görüntü | birden fazla üyeli grup: {(uye_sayisi > 1).sum()} | en büyük grup: {uye_sayisi.max()}")
splits = grup_bol(grup)
etiket = np.empty(len(X), dtype=object)
for ad, idx in splits.items():
    etiket[idx] = ad
bolme = pd.DataFrame({"gorsel": [p[0] for p in pairs], "maske": [p[1] for p in pairs], "grup": grup, "bolme": etiket})
bolme.to_csv(OUT / "bolme.csv", index=False)
print({ad: len(idx) for ad, idx in splits.items()})

# %% [markdown]
# ## 6. Veri artırma (yalnızca eğitim kümesine)
# Çevirme, döndürme/ölçekleme, parlaklık-kontrast ve hafif bulanıklık. Doğrulama ve test kümesi artırılmaz.

# %%
augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Affine(scale=(0.8, 1.2), rotate=(-15, 15), p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
])
ilk4 = splits["train"][:4]
fig, ax = plt.subplots(2, 4, figsize=(12, 6.4))
for c, i in enumerate(ilk4):
    r = augment(image=X[i], mask=Y[i])
    ax[0, c].imshow(kaplama(X[i], Y[i])); ax[0, c].set_title("Özgün + maske", fontsize=9); ax[0, c].axis("off")
    ax[1, c].imshow(kaplama(r["image"], r["mask"])); ax[1, c].set_title("Artırılmış + maske", fontsize=9); ax[1, c].axis("off")
fig.suptitle("Veri artırma: maske görüntüyle birlikte dönüşür")
kaydet("artirma.png")

# %% [markdown]
# ### Veri düzeyinde denetimler (bölüm 2–6'dan önce yazıldı)

# %%
BEKLENEN = 40 if SENTETIK else 2667   # SENTETIK: yerel duman testi
assert len(pairs) == BEKLENEN, f"{len(pairs)} çift bulundu, {BEKLENEN} bekleniyordu. Veri seti ekli mi?"
assert X.shape == (len(pairs), 224, 224, 3) and X.dtype == np.uint8
assert Y.shape == (len(pairs), 224, 224) and set(np.unique(Y).tolist()) <= {0, 1}
assert 0.05 < Y.mean() < 0.8, f"insan piksel oranı beklenmedik: {Y.mean():.3f}"
assert len(ORIG) == len(pairs)

assert {"parlaklik", "netlik", "insan_orani"} <= set(kalite.columns) and len(kalite) == len(pairs)

assert set(splits) == {"train", "val", "test"}
assert sum(len(v) for v in splits.values()) == len(pairs)
assert all(len(v) > 0 for v in splits.values())
for _k1, _k2 in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not (set(grup[splits[_k1]]) & set(grup[splits[_k2]])), f"sızıntı: {_k1}-{_k2}"
    assert not (set(splits[_k1]) & set(splits[_k2]))

# Artırma: görüntü ve maske aynı dönüşümü görmeli
_donus = A.Compose([A.HorizontalFlip(p=1.0)])(image=X[0], mask=Y[0])
assert np.array_equal(_donus["mask"], Y[0][:, ::-1]) and np.array_equal(_donus["image"], X[0][:, ::-1])
_r = augment(image=X[0], mask=Y[0])
assert _r["image"].shape == (224, 224, 3) and _r["image"].dtype == np.uint8
assert _r["mask"].shape == (224, 224) and set(np.unique(_r["mask"]).tolist()) <= {0, 1}

for _ad in ["veri_ozeti.csv", "ornekler.png", "kalite.csv", "kalite_ornekleri.png",
            "on_isleme_denemesi.png", "bolme.csv", "artirma.png"]:
    assert (OUT / _ad).exists(), f"{_ad} yazılmadı"
print("Veri denetimleri geçti")

# %% [markdown]
# ## 7. Ölçütler ve temel yöntem (GrabCut)
# Ana ölçüt görüntü başına **IoU** (kesişim / birleşim), yardımcı ölçüt **Dice**. Arka plan pikselleri çoğunlukta
# olduğu için piksel doğruluğu tek başına yanıltıcıdır. Temel yöntem: OpenCV GrabCut; her kenardan %10 içeride
# sabit bir dikdörtgeni başlangıç olarak alır (insan aranmaz, yalnızca renk istatistiği kullanılır).

# %%
def iou_per_image(y_true, y_pred):
    """Görüntü başına IoU. Girdi: (n, H, W) bool veya 0/1. İkisi de boşsa 1."""
    a, b = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    kesisim = (a & b).reshape(len(a), -1).sum(axis=1)
    birlesim = (a | b).reshape(len(a), -1).sum(axis=1)
    return np.where(birlesim == 0, 1.0, kesisim / np.maximum(birlesim, 1))


def dice_per_image(y_true, y_pred):
    a, b = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    kesisim = (a & b).reshape(len(a), -1).sum(axis=1)
    toplam = a.reshape(len(a), -1).sum(axis=1) + b.reshape(len(b), -1).sum(axis=1)
    return np.where(toplam == 0, 1.0, 2 * kesisim / np.maximum(toplam, 1))


def grabcut_predict(rgb, tur=5, kenar=0.10):
    """GrabCut temel yöntemi: (H, W) uint8 {0,1} maske."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    maske = np.zeros((h, w), np.uint8)
    dikdortgen = (int(w * kenar), int(h * kenar), int(w * (1 - 2 * kenar)), int(h * (1 - 2 * kenar)))
    arka, on = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, maske, dikdortgen, arka, on, tur, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.zeros((h, w), np.uint8)
    return np.where((maske == cv2.GC_FGD) | (maske == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)


t0 = time.time()
gc_val = np.stack([grabcut_predict(x) for x in X[splits["val"]]])
gc_iou = iou_per_image(Y[splits["val"]], gc_val)
gc_dice = dice_per_image(Y[splits["val"]], gc_val)
print(f"GrabCut doğrulama: IoU {gc_iou.mean():.3f} | Dice {gc_dice.mean():.3f} | {time.time() - t0:.0f} sn")

# %% [markdown]
# ## 8. Model: MobileNetV2 kodlayıcılı U-Net
# - İlk katman `Rescaling(1/127.5, offset=-1)`: normalizasyon **modelin içindedir**; telefon 0–255 değerlerini verir.
# - Kodlayıcı: ImageNet ağırlıklı MobileNetV2; 5 çıkış (112, 56, 28, 14, 7 çözünürlük). `training=False` ile çağrılır,
#   böylece ince ayarda BatchNorm istatistikleri bozulmaz.
# - Çözücü: 4 blok (bilinear büyütme, atlama bağlantısıyla birleştirme, Conv-BN-ReLU, Dropout) + son büyütme.
# - Çıkış: 224×224×1 sigmoid. `gradcam_hedef` katmanı Grad-CAM için kullanılır.

# %%
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import keras
from keras import layers, ops
from matplotlib.patches import FancyBboxPatch

assert int(keras.__version__.split(".")[0]) >= 3, f"Keras 3 gerekli, bulunan: {keras.__version__}"
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))

AGIRLIK = "imagenet"
try:
    keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=AGIRLIK)
except Exception as hata:   # ağırlık indirilemedi
    if SENTETIK:
        AGIRLIK = None
        print("ImageNet ağırlığı indirilemedi, yerel testte rastgele başlatılıyor:", hata)
    else:
        raise RuntimeError("ImageNet ağırlıkları indirilemedi: notebook ayarlarında Internet = On olmalı.") from hata

ATLAMA_KATMANLARI = ["block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu"]
DIP_KATMANI = "block_16_project"


def build_unet(img_size=IMG_SIZE, agirlik="imagenet", dropout=0.3):
    giris = keras.Input((img_size, img_size, 3), name="goruntu")
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="normalize")(giris)
    govde = keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False, weights=agirlik)
    kodlayici = keras.Model(govde.input, [govde.get_layer(a).output for a in ATLAMA_KATMANLARI + [DIP_KATMANI]], name="kodlayici")
    s1, s3, s6, s13, dip = kodlayici(x, training=False)

    def blok(x, atlama, filtre, ad):
        x = layers.UpSampling2D(2, interpolation="bilinear", name=f"{ad}_buyut")(x)
        x = layers.Concatenate(name=f"{ad}_birlestir")([x, atlama])
        x = layers.Conv2D(filtre, 3, padding="same", use_bias=False, name=f"{ad}_conv1")(x)
        x = layers.BatchNormalization(name=f"{ad}_bn1")(x)
        x = layers.ReLU(name=f"{ad}_relu1")(x)
        x = layers.Dropout(dropout, name=f"{ad}_dropout")(x)
        x = layers.Conv2D(filtre, 3, padding="same", use_bias=False, name=f"{ad}_conv2")(x)
        x = layers.BatchNormalization(name=f"{ad}_bn2")(x)
        return layers.ReLU(name=f"{ad}_relu2")(x)

    x = blok(dip, s13, 256, "d1")   # 7 -> 14
    x = blok(x, s6, 128, "d2")      # 14 -> 28
    x = blok(x, s3, 64, "d3")       # 28 -> 56
    x = blok(x, s1, 32, "d4")       # 56 -> 112
    x = layers.UpSampling2D(2, interpolation="bilinear", name="son_buyut")(x)   # 112 -> 224
    x = layers.Conv2D(16, 3, padding="same", use_bias=False, name="son_conv")(x)
    x = layers.BatchNormalization(name="son_bn")(x)
    x = layers.ReLU(name="gradcam_hedef")(x)
    cikis = layers.Conv2D(1, 1, activation="sigmoid", name="maske")(x)
    return keras.Model(giris, cikis, name="insan_unet")


@keras.saving.register_keras_serializable(package="insanseg")
def dice_kaybi(y_true, y_pred):
    y_true = ops.cast(y_true, y_pred.dtype)
    kesisim = ops.sum(y_true * y_pred, axis=(1, 2, 3))
    toplam = ops.sum(y_true, axis=(1, 2, 3)) + ops.sum(y_pred, axis=(1, 2, 3))
    return 1.0 - (2.0 * kesisim + 1.0) / (toplam + 1.0)


@keras.saving.register_keras_serializable(package="insanseg")
def bce_dice_kaybi(y_true, y_pred):
    bce = ops.mean(keras.losses.binary_crossentropy(y_true, y_pred), axis=(1, 2))
    return bce + dice_kaybi(y_true, y_pred)


@keras.saving.register_keras_serializable(package="insanseg")
def iou(y_true, y_pred):
    y_true = ops.cast(y_true, "float32")
    tahmin = ops.cast(y_pred > 0.5, "float32")
    kesisim = ops.sum(y_true * tahmin, axis=(1, 2, 3))
    birlesim = ops.sum(y_true, axis=(1, 2, 3)) + ops.sum(tahmin, axis=(1, 2, 3)) - kesisim
    return ops.mean((kesisim + 1e-7) / (birlesim + 1e-7))


def mimari_semasi(yol):
    fig, ax = plt.subplots(figsize=(15, 3.6))
    ax.axis("off"); ax.set_xlim(0, 15.2); ax.set_ylim(0, 3.4)
    kutular = [
        ("Girdi\n224×224×3\n(0–255)", "#DDE6F3", 2.0),
        ("Rescaling\nx/127.5 − 1", "#E8E8E8", 2.0),
        ("MobileNetV2 kodlayıcı\n(ImageNet ağırlıklı)\n112 → 56 → 28 → 14 → 7", "#F9D9B8", 3.3),
        ("Çözücü ×4\nbilinear büyütme + atlama\nConv-BN-ReLU + Dropout", "#D5ECD4", 3.5),
        ("Çıkış\n224×224×1\nsigmoid (insan olasılığı)", "#F3D6D6", 2.6),
    ]
    x, merkezler = 0.2, []
    for k, (metin, renk, g) in enumerate(kutular):
        ax.add_patch(FancyBboxPatch((x, 0.4), g, 2.0, boxstyle="round,pad=0.05", fc=renk, ec="#444"))
        ax.text(x + g / 2, 1.4, metin, ha="center", va="center", fontsize=9)
        merkezler.append(x + g / 2)
        x += g
        if k < len(kutular) - 1:
            ax.annotate("", xy=(x + 0.33, 1.4), xytext=(x + 0.03, 1.4), arrowprops=dict(arrowstyle="->", lw=1.5))
            x += 0.36
    ax.annotate("", xy=(merkezler[3], 2.55), xytext=(merkezler[2], 2.55),
                arrowprops=dict(arrowstyle="->", lw=1.5, connectionstyle="arc3,rad=-0.35", color="#888"))
    ax.text((merkezler[2] + merkezler[3]) / 2, 3.2, "atlama bağlantıları", ha="center", fontsize=9, color="#555")
    ax.set_title("U-Net mimarisi (özet)")
    plt.savefig(yol, dpi=130, bbox_inches="tight")
    plt.show()
    plt.close("all")


# %% [markdown]
# ## 9. Eğitim
# Adım A: kodlayıcı donuk, öğrenme oranı 1e-3. Adım B (yalnız tam eğitimde): `block_10` ve sonrası açık
# (BatchNorm hariç), öğrenme oranı 1e-5. Kayıp: BCE + Dice. Aşırı öğrenmeye karşı: veri artırma, Dropout 0,3,
# erken durdurma (doğrulama IoU, sabır 6), öğrenme oranı azaltma. Tam eğitimde aynı ayarlarla **artırmasız** ikinci
# bir eğitim de yapılır; iki eğrinin farkı raporda aşırı öğrenme tartışmasının kanıtıdır.

# %%
EPOCH_A = 1 if SENTETIK else (2 if HIZLI else 15)
EPOCH_B = 1 if SENTETIK else 30


class SegVeri(keras.utils.PyDataset):
    """Bellekteki diziden batch üretir; `artir` verilirse görüntü ve maske birlikte dönüştürülür."""

    def __init__(self, X, Y, idx, batch=BATCH, artir=None, karistir=False):
        super().__init__(workers=0)
        self.X, self.Y, self.idx = X, Y, np.asarray(idx)
        self.batch, self.artir, self.karistir = batch, artir, karistir
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.batch))

    def __getitem__(self, i):
        xs, ys = [], []
        for j in self.sira[i * self.batch:(i + 1) * self.batch]:
            x, y = self.X[j], self.Y[j]
            if self.artir is not None:
                r = self.artir(image=x, mask=y)
                x, y = r["image"], r["mask"]
            xs.append(x)
            ys.append(y)
        return np.stack(xs).astype("float32"), np.stack(ys)[..., None].astype("float32")

    def on_epoch_end(self):
        self.sira = np.random.permutation(self.idx) if self.karistir else self.idx


def derle(model, ogrenme_orani):
    model.compile(optimizer=keras.optimizers.Adam(ogrenme_orani), loss=bce_dice_kaybi, metrics=[iou])


def tahmin_et(model, idx, batch=32):
    return model.predict(X[idx].astype("float32"), batch_size=batch, verbose=0)[..., 0]


def val_iou_hesapla(model):
    vi = splits["val"]
    return float(iou_per_image(Y[vi], tahmin_et(model, vi) > THRESHOLD).mean())


def tam_egitim(ad, artirma, hizli):
    keras.utils.set_random_seed(SEED)
    model = build_unet(agirlik=AGIRLIK)
    tr = SegVeri(X, Y, splits["train"], artir=augment if artirma else None, karistir=True)
    va = SegVeri(X, Y, splits["val"])
    kodlayici = model.get_layer("kodlayici")
    gecmis = {"loss": [], "iou": [], "val_loss": [], "val_iou": []}

    def ekle(h):
        for k in gecmis:
            gecmis[k] += [float(v) for v in h.history[k]]

    def geri_cagrilar(adim):
        return [
            keras.callbacks.EarlyStopping(monitor="val_iou", mode="max", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_iou", mode="max", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
            keras.callbacks.ModelCheckpoint(str(GECICI / f"agirlik_{ad}_{adim}.weights.h5"), monitor="val_iou", mode="max",
                                            save_best_only=True, save_weights_only=True),
        ]

    t0 = time.time()
    kodlayici.trainable = False
    derle(model, 1e-3)
    ekle(model.fit(tr, validation_data=va, epochs=EPOCH_A, callbacks=geri_cagrilar("A"), verbose=2))
    b_basi = len(gecmis["loss"])
    if not hizli:
        kodlayici.trainable = True
        acik = False
        for kat in kodlayici.layers:
            acik = acik or kat.name.startswith("block_10")
            kat.trainable = acik and not isinstance(kat, layers.BatchNormalization)
        derle(model, 1e-5)
        ekle(model.fit(tr, validation_data=va, epochs=EPOCH_B, callbacks=geri_cagrilar("B"), verbose=2))
    return model, gecmis, b_basi, time.time() - t0


def egitimleri_calistir():
    kosular = [("artirmali", True)] + ([] if HIZLI else [("artirmasiz", False)])
    modeller = {}
    for ad, artirma in kosular:
        print(f"\n=== Eğitim: {ad} ===")
        model, gecmis, b_basi, sure = tam_egitim(ad, artirma, HIZLI)
        v = val_iou_hesapla(model)
        modeller[ad] = {"model": model, "gecmis": gecmis, "b_basi": b_basi, "sure": sure, "val_iou": v}
        print(f"{ad}: doğrulama IoU = {v:.4f} | süre {sure / 60:.1f} dk")
    secilen = max(modeller, key=lambda k: modeller[k]["val_iou"])   # seçim yalnızca doğrulama ile
    print("Seçilen model:", secilen)
    return {"modeller": modeller, "secilen": secilen, "model": modeller[secilen]["model"]}


SON = egitimleri_calistir()

# %%
# Doğrulama tablosu ve mimari kayıtları
vi = splits["val"]
p_val = tahmin_et(SON["model"], vi)
val_tablo = pd.DataFrame([
    ("GrabCut (temel yöntem)", gc_iou.mean(), gc_dice.mean()),
    (f"U-Net ({SON['secilen']})", iou_per_image(Y[vi], p_val > THRESHOLD).mean(), dice_per_image(Y[vi], p_val > THRESHOLD).mean()),
], columns=["yontem", "iou", "dice"]).round(4)
val_tablo.to_csv(OUT / "val_sonuclari.csv", index=False)
print(val_tablo.to_string(index=False))

satirlar = []
SON["model"].summary(print_fn=lambda s, **kw: satirlar.append(s), line_length=110)
SON["model"].get_layer("kodlayici").summary(print_fn=lambda s, **kw: satirlar.append(s), line_length=110)
(OUT / "mimari.txt").write_text("\n".join(satirlar), encoding="utf-8")
mimari_semasi(OUT / "mimari.png")

# %% [markdown]
# ## 10. Modeli telefon için kaydet (TFLite)
# Keras 3'te doğrudan dönüştürme bazı sürümlerde hata verdiği için model önce SavedModel olarak dışa aktarılır,
# sonra float16 ağırlıklı TFLite'a çevrilir. Girdi/çıktı float32 kalır: telefon 0–255 değerlerini verir,
# [1, 224, 224, 3] girer, [1, 224, 224, 1] olasılık çıkar.

# %%
def tflite_yaz(model, yol, fp16=True):
    kayit = GECICI / "saved_model"
    if kayit.exists():
        shutil.rmtree(kayit)
    model.export(str(kayit))
    donusturucu = tf.lite.TFLiteConverter.from_saved_model(str(kayit))
    donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
    if fp16:
        donusturucu.target_spec.supported_types = [tf.float16]
    veri = donusturucu.convert()
    Path(yol).write_bytes(veri)
    return len(veri) / 1e6


def tflite_tahmin(yol, xs):
    """TFLite modelini tek tek çalıştırır: (olasılıklar (n,H,W), girdi ayrıntısı, çıktı ayrıntısı)."""
    try:   # tf.lite.Interpreter kaldırılma sürecinde: önce LiteRT, yoksa TensorFlow'unki
        from ai_edge_litert.interpreter import Interpreter as Yorumlayici
    except ImportError:
        Yorumlayici = tf.lite.Interpreter
    yor = Yorumlayici(model_path=str(yol))
    yor.allocate_tensors()
    gir, cik = yor.get_input_details()[0], yor.get_output_details()[0]
    sonuc = []
    for x in xs:
        yor.set_tensor(gir["index"], x[None].astype(np.float32))
        yor.invoke()
        sonuc.append(yor.get_tensor(cik["index"])[0, ..., 0])
    return np.stack(sonuc), gir, cik


TFLITE_MB = tflite_yaz(SON["model"], OUT / "person_seg.tflite")
print(f"person_seg.tflite yazıldı: {TFLITE_MB:.1f} MB")


def altin_kaydet(n=3):
    """Telefon eşleşme testi için 3 doğrulama fotoğrafı ve modelin bulduğu insan oranları."""
    klasor = OUT / "altin"
    klasor.mkdir(parents=True, exist_ok=True)
    adaylar = [int(i) for i in splits["val"] if 0.10 < insan_orani[i] < 0.60]
    secilen = adaylar[:n] if len(adaylar) >= n else [int(i) for i in splits["val"][:n]]
    sonuc = {}
    for k, i in enumerate(secilen):
        ad = f"altin_{k + 1}.jpg"
        cv2.imwrite(str(klasor / ad), cv2.imread(pairs[i][0], cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        okunan = cv2.cvtColor(cv2.imread(str(klasor / ad)), cv2.COLOR_BGR2RGB)
        girdi = cv2.resize(okunan, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype("float32")
        p, _, _ = tflite_tahmin(OUT / "person_seg.tflite", girdi[None])
        sonuc[ad] = round(float((p[0] > THRESHOLD).mean()), 4)
    (klasor / "altin.json").write_text(json.dumps(sonuc, indent=1), encoding="utf-8")
    return sonuc


print("Altın test oranları:", altin_kaydet())


def egitim_bilgisi_yaz():
    try:
        gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        gpu = ""
    satirlar = [
        ("python", platform.python_version()), ("tensorflow", tf.__version__), ("keras", keras.__version__),
        ("numpy", np.__version__), ("opencv", cv2.__version__), ("albumentations", A.__version__),
        ("donanim", gpu or "GPU yok (CPU)"),
        ("mod", "HIZLI (2 epoch, yalnız adım A)" if HIZLI else "TAM (adım A + B)"),
        ("parametre_sayisi", SON["model"].count_params()),
        ("girdi_cikti", "[1,224,224,3] float32 (0-255 RGB) -> [1,224,224,1] float32"),
        ("batch", BATCH), ("kayip", "BCE + Dice"), ("optimizer", "Adam"),
        ("ogrenme_orani_A", "1e-3 (kodlayici donuk)"), ("ogrenme_orani_B", "1e-5 (block_10 ve sonrasi acik)"),
        ("en_fazla_epoch_A_B", f"{EPOCH_A} / {0 if HIZLI else EPOCH_B}"),
        ("erken_durdurma", "val_iou, sabir 6"), ("dropout", 0.3), ("tohum", SEED),
        ("secilen_model", SON["secilen"]),
        ("tflite_boyut_mb", round(TFLITE_MB, 2)),
    ]
    for ad, s in SON["modeller"].items():
        satirlar += [(f"{ad}_egitim_suresi_dk", round(s["sure"] / 60, 2)), (f"{ad}_dogrulama_iou", round(s["val_iou"], 4)),
                     (f"{ad}_epoch_sayisi", len(s["gecmis"]["loss"]))]
    pd.DataFrame(satirlar, columns=["ozellik", "deger"]).to_csv(OUT / "egitim_bilgisi.csv", index=False)


egitim_bilgisi_yaz()

# %% [markdown]
# ### Model denetimleri (bölüm 7–10'dan önce yazıldı)

# %%
# IoU ve Dice
_y = Y[:4].astype(bool)
assert np.allclose(iou_per_image(_y, _y), 1.0)
assert np.allclose(iou_per_image(_y, ~_y), 0.0)
assert np.allclose(dice_per_image(_y, _y), 1.0)
_bos = np.zeros((2, 8, 8), bool)
assert np.allclose(iou_per_image(_bos, _bos), 1.0)          # ikisi de boşsa tam isabet
_yari = np.zeros((1, 4, 4), bool); _yari[0, :, :2] = True
_tah = np.zeros((1, 4, 4), bool); _tah[0, :, :1] = True
assert np.isclose(iou_per_image(_yari, _tah)[0], 0.5)         # kesişim 4, birleşim 8
assert np.isclose(dice_per_image(_yari, _tah)[0], 2 * 4 / (8 + 4))

# GrabCut temel yöntemi
_gc = grabcut_predict(X[splits["val"][0]])
assert _gc.shape == (224, 224) and set(np.unique(_gc).tolist()) <= {0, 1}

# Model yapısı: giriş/çıkış, normalizasyon modelin içinde, Grad-CAM katmanı
_m = build_unet(agirlik=AGIRLIK)
assert _m.input_shape == (None, 224, 224, 3)
assert _m.output_shape == (None, 224, 224, 1)
assert _m.get_layer("normalize") is not None and _m.get_layer("gradcam_hedef") is not None
_o = _m.predict(X[:2].astype("float32"), verbose=0)           # 0-255 giriş doğrudan verilir
assert _o.shape == (2, 224, 224, 1) and 0.0 <= float(_o.min()) and float(_o.max()) <= 1.0

# Veri üreteci
_vt = SegVeri(X, Y, splits["train"], artir=augment, karistir=True)
assert len(_vt) == int(np.ceil(len(splits["train"]) / BATCH))
_xb, _yb = _vt[0]
assert _xb.dtype == np.float32 and _xb.shape[1:] == (224, 224, 3) and _xb.max() > 1.0
assert _yb.shape[1:] == (224, 224, 1) and set(np.unique(_yb).tolist()) <= {0.0, 1.0}

# Eğitim sonrası: kayıtlar, TFLite dosyası, Keras ile uyum
assert SON["secilen"] in SON["modeller"]
assert {"loss", "iou", "val_loss", "val_iou"} <= set(SON["modeller"][SON["secilen"]]["gecmis"])
for _ad in ["mimari.txt", "mimari.png", "val_sonuclari.csv", "egitim_bilgisi.csv", "person_seg.tflite"]:
    assert (OUT / _ad).exists(), f"{_ad} yazılmadı"
_vi = splits["val"][:20]
_pk = SON["model"].predict(X[_vi].astype("float32"), verbose=0)[..., 0]
_pt, _gir, _cik = tflite_tahmin(OUT / "person_seg.tflite", X[_vi].astype("float32"))
assert list(_gir["shape"]) == [1, 224, 224, 3] and _gir["dtype"] == np.float32
assert list(_cik["shape"]) == [1, 224, 224, 1] and _cik["dtype"] == np.float32
assert np.mean(np.abs(_pk - _pt)) < 0.01, f"Keras-TFLite farkı: {np.mean(np.abs(_pk - _pt)):.4f}"
_altin = json.loads((OUT / "altin" / "altin.json").read_text(encoding="utf-8"))
assert len(_altin) == 3 and all((OUT / "altin" / ad).exists() for ad in _altin)
print("Model denetimleri geçti")

# %% [markdown]
# ## 11. Test sonuçları (yalnızca tam eğitimde, test kümesi bir kez)
# Test kümesi eğitimde, ayar seçiminde veya model seçiminde kullanılmadı. Bu bölüm yalnızca `HIZLI = False` iken
# çalışır. Tablo: temel yöntem (GrabCut), seçilen U-Net (Keras) ve telefona giden TFLite modeli.

# %%
def piksel_karisiklik(y_true, y_pred):
    """[[TN, FP], [FN, TP]] piksel sayıları."""
    a = np.asarray(y_true).astype(bool).ravel()
    b = np.asarray(y_pred).astype(bool).ravel()
    return np.array([[int((~a & ~b).sum()), int((~a & b).sum())],
                     [int((a & ~b).sum()), int((a & b).sum())]])


def olcut_satiri(ad, y_true, y_pred):
    c = piksel_karisiklik(y_true, y_pred)
    tn, fp, fn, tp = c.ravel()
    return {"yontem": ad,
            "iou": float(iou_per_image(y_true, y_pred).mean()),
            "dice": float(dice_per_image(y_true, y_pred).mean()),
            "piksel_dogrulugu": float((tp + tn) / c.sum()),
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1))}


def test_calistir():
    ti = splits["test"]
    yt = Y[ti]
    p_unet = tahmin_et(SON["model"], ti)
    gc = np.stack([grabcut_predict(x) for x in X[ti]])
    p_tfl, _, _ = tflite_tahmin(OUT / "person_seg.tflite", X[ti].astype("float32"))
    satirlar = [olcut_satiri("GrabCut (temel yöntem)", yt, gc),
                olcut_satiri(f"U-Net ({SON['secilen']}, Keras)", yt, p_unet > THRESHOLD),
                olcut_satiri("U-Net (TFLite float16)", yt, p_tfl > THRESHOLD)]
    tablo = pd.DataFrame(satirlar).round(4)
    tablo.to_csv(OUT / "test_sonuclari.csv", index=False)
    print(tablo.to_string(index=False))
    fark = abs(satirlar[1]["iou"] - satirlar[2]["iou"])
    print(("UYARI: " if fark > 0.005 else "Tamam: ") + f"Keras ile TFLite arasındaki IoU farkı {fark:.4f}")
    return {"ti": ti, "yt": yt, "p_unet": p_unet, "gc": gc, "p_tfl": p_tfl,
            "iou_unet": iou_per_image(yt, p_unet > THRESHOLD), "iou_gc": iou_per_image(yt, gc)}


TEST = None
if not HIZLI:
    TEST = test_calistir()

# %% [markdown]
# ## 12. Grafikler
# Eğitim/doğrulama eğrileri, artırmalı ve artırmasız eğitimin karşılaştırması (aşırı öğrenme), piksel düzeyi
# karışıklık matrisi ve Precision-Recall eğrisi.

# %%
def grafikler():
    from matplotlib.ticker import MaxNLocator
    from sklearn.metrics import precision_recall_curve, average_precision_score

    s = SON["modeller"][SON["secilen"]]
    g = s["gecmis"]
    e = np.arange(1, len(g["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(e, g["loss"], label="Eğitim"); ax[0].plot(e, g["val_loss"], label="Doğrulama")
    ax[0].set_ylabel("Kayıp (BCE + Dice)"); ax[0].set_title("Kayıp eğrisi")
    ax[1].plot(e, g["iou"], label="Eğitim"); ax[1].plot(e, g["val_iou"], label="Doğrulama")
    ax[1].set_ylabel("IoU"); ax[1].set_title("IoU eğrisi")
    for a in ax:
        a.set_xlabel("Epoch"); a.legend(); a.xaxis.set_major_locator(MaxNLocator(integer=True))
        if 0 < s["b_basi"] < len(e):
            a.axvline(s["b_basi"] + 0.5, color="gray", ls="--")
    kaydet("egitim_egrileri.png")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for ad, renk in [("artirmali", "#4C78A8"), ("artirmasiz", "#E45756")]:
        h = SON["modeller"][ad]["gecmis"]
        ee = np.arange(1, len(h["loss"]) + 1)
        ax[0].plot(ee, h["iou"], color=renk, ls="--", label=f"{ad} eğitim")
        ax[0].plot(ee, h["val_iou"], color=renk, label=f"{ad} doğrulama")
        ax[1].plot(ee, h["loss"], color=renk, ls="--", label=f"{ad} eğitim")
        ax[1].plot(ee, h["val_loss"], color=renk, label=f"{ad} doğrulama")
        ax[2].plot(ee, np.array(h["iou"]) - np.array(h["val_iou"]), color=renk, label=ad)
    ax[0].set_ylabel("IoU"); ax[0].set_title("IoU: artırmalı ve artırmasız")
    ax[1].set_ylabel("Kayıp"); ax[1].set_title("Kayıp: artırmalı ve artırmasız")
    ax[2].set_ylabel("Eğitim IoU − doğrulama IoU"); ax[2].set_title("Aşırı öğrenme farkı"); ax[2].axhline(0, color="gray", lw=0.8)
    for a in ax:
        a.set_xlabel("Epoch"); a.legend(fontsize=8); a.xaxis.set_major_locator(MaxNLocator(integer=True))
    kaydet("asiri_ogrenme.png")

    c = piksel_karisiklik(TEST["yt"], TEST["p_unet"] > THRESHOLD)
    n = c / c.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"%{100 * n[i, j]:.1f}\n({c[i, j]:,})", ha="center", va="center", color="white" if n[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["Arka plan", "İnsan"]); ax.set_yticks([0, 1], ["Arka plan", "İnsan"])
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title("Piksel düzeyi karışıklık matrisi (test, satır normalize)", fontsize=9)
    kaydet("karisiklik_matrisi.png")

    yt, p = TEST["yt"].ravel(), TEST["p_unet"].ravel()
    secim = np.random.RandomState(SEED).choice(len(yt), min(1_000_000, len(yt)), replace=False)
    pr, rc, _ = precision_recall_curve(yt[secim], p[secim])
    ap = average_precision_score(yt[secim], p[secim])
    gc_s = olcut_satiri("gc", TEST["yt"], TEST["gc"])
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(rc, pr, label=f"U-Net (AP = {ap:.3f})")
    ax.scatter([gc_s["recall"]], [gc_s["precision"]], color="red", marker="x", s=60, label="GrabCut (tek nokta)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.01)
    ax.set_title("Precision-Recall eğrisi (test, 1 milyon rastgele piksel)", fontsize=9); ax.legend()
    kaydet("pr_egrisi.png")


if not HIZLI:
    grafikler()

# %% [markdown]
# ## 13. Görsel sonuçlar
# En iyi 5 ve en kötü 5 test görüntüsü (U-Net IoU'suna göre). Yeşil: gerçek maske, kırmızı: U-Net, mavi: GrabCut.

# %%
def gorsel_sonuclar():
    sira = np.argsort(TEST["iou_unet"])
    for dosya, idx, baslik in [("en_iyi_5.png", sira[::-1][:5], "En başarılı 5 test görüntüsü"),
                               ("en_kotu_5.png", sira[:5], "En başarısız 5 test görüntüsü")]:
        k = len(idx)
        fig, ax = plt.subplots(4, k, figsize=(3 * k, 12.4), squeeze=False)
        for c, j in enumerate(idx):
            x = X[TEST["ti"][j]]
            ax[0, c].imshow(x); ax[0, c].set_title(f"U-Net IoU {TEST['iou_unet'][j]:.2f} | GrabCut {TEST['iou_gc'][j]:.2f}", fontsize=8)
            ax[1, c].imshow(kaplama(x, TEST["yt"][j], (0, 200, 0)))
            ax[2, c].imshow(kaplama(x, TEST["p_unet"][j] > THRESHOLD, (255, 0, 0)))
            ax[3, c].imshow(kaplama(x, TEST["gc"][j], (0, 80, 255)))
            for r in range(4):
                ax[r, c].axis("off")
        for r, ad in enumerate(["Görüntü", "Gerçek maske", "U-Net tahmini", "GrabCut tahmini"]):
            ax[r, 0].text(-0.08, 0.5, ad, transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right")
        fig.suptitle(baslik)
        kaydet(dosya)


if not HIZLI:
    gorsel_sonuclar()

# %% [markdown]
# ## 14. Hata analizi
# Test görüntüleri parlaklık, netlik (Laplacian varyansı) ve kişinin karedeki alanına göre üçer dilime ayrılır;
# dilim başına ortalama IoU hataların hangi koşullarda yoğunlaştığını gösterir. En kötü 20 görüntü listelenir:
# `en_kotu_20.csv` içindeki `aci`, `ortusme`, `olcek`, `bulaniklik` sütunları görüntülere bakılarak elle doldurulur.

# %%
def dilim_tablosu(iou_deger, ozellik, ad):
    """Özelliği üçer eşit dilime böler (düşük/orta/yüksek) ve dilim başına ortalama IoU verir."""
    ozellik = np.asarray(ozellik, dtype=float)
    kova = pd.qcut(pd.Series(ozellik).rank(method="first"), 3, labels=["düşük", "orta", "yüksek"])
    df = pd.DataFrame({"iou": np.asarray(iou_deger, dtype=float), "ozellik": ozellik, "dilim": kova})
    t = df.groupby("dilim", observed=True).agg(goruntu_sayisi=("iou", "size"), ozellik_ortalama=("ozellik", "mean"),
                                               ort_iou=("iou", "mean")).reset_index()
    t.insert(0, "ozellik", ad)
    return t


def hata_analizi():
    kt = kalite.iloc[TEST["ti"]].reset_index(drop=True)
    tablolar = [dilim_tablosu(TEST["iou_unet"], kt.parlaklik, "parlaklık"),
                dilim_tablosu(TEST["iou_unet"], kt.netlik, "netlik"),
                dilim_tablosu(TEST["iou_unet"], kt.insan_orani, "insan alanı")]
    tum = pd.concat(tablolar, ignore_index=True)
    tum.round(4).to_csv(OUT / "hata_analizi.csv", index=False)
    print(tum.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for a, t, ad in zip(ax, tablolar, ["Parlaklık", "Netlik (düşük = bulanık)", "Kişinin kare içindeki alanı"]):
        a.bar(t["dilim"].astype(str), t["ort_iou"], color=["#E45756", "#F2B134", "#54A24B"])
        a.set_xlabel(f"{ad} dilimi"); a.set_title(ad); a.set_ylim(0, 1)
    ax[0].set_ylabel("Ortalama IoU (test)")
    kaydet("hata_analizi.png")

    n = min(20, len(kt))
    kotu = np.argsort(TEST["iou_unet"])[:n]
    pd.DataFrame({"dosya": kt.dosya.iloc[kotu].values, "iou": TEST["iou_unet"][kotu].round(4),
                  "parlaklik": kt.parlaklik.iloc[kotu].round(1).values, "netlik": kt.netlik.iloc[kotu].round(1).values,
                  "insan_orani": kt.insan_orani.iloc[kotu].round(3).values,
                  "aci": "", "ortusme": "", "olcek": "", "bulaniklik": "", "not": ""}).to_csv(OUT / "en_kotu_20.csv", index=False)
    sutun = 5
    satir = int(np.ceil(n / sutun))
    fig, ax = plt.subplots(satir, sutun, figsize=(3 * sutun, 3.2 * satir), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for k, j in enumerate(kotu):
        a = ax[k // sutun, k % sutun]
        a.imshow(kaplama(X[TEST["ti"][j]], TEST["p_unet"][j] > THRESHOLD, (255, 0, 0)))
        a.set_title(f"{k + 1}. IoU {TEST['iou_unet'][j]:.2f}", fontsize=8)
    fig.suptitle("En kötü 20 test görüntüsü (kırmızı: U-Net tahmini)")
    kaydet("en_kotu_20.png")


if not HIZLI:
    hata_analizi()

# %% [markdown]
# ## 15. Açıklanabilirlik: Grad-CAM
# Hedef: modelin "insan" dediği piksellerin olasılık toplamı. Isı haritası, son çözücü katmanın (`gradcam_hedef`)
# aktivasyonlarının bu hedefe katkısını gösterir: model kararını görüntünün hangi bölgesine bakarak verdi.

# %%
def gradcam_haritasi(model, x):
    """(224, 224) float, 0-1 arası Grad-CAM haritası. `x`: (224, 224, 3) float32, 0-255."""
    hedef = model.get_layer("gradcam_hedef")
    gm = keras.Model(model.inputs, [hedef.output, model.output])
    with tf.GradientTape() as tape:
        fmap, tahmin = gm(tf.convert_to_tensor(x[None]), training=False)
        skor = tf.reduce_sum(tahmin * tf.cast(tahmin > THRESHOLD, tahmin.dtype))
    grad = tape.gradient(skor, fmap)
    agirlik = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(agirlik * fmap, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def gradcam_calistir():
    sira = np.argsort(TEST["iou_unet"])
    secilen = [(j, "Başarılı") for j in sira[::-1][:4]] + [(j, "Başarısız") for j in sira[:2]]
    fig, ax = plt.subplots(3, len(secilen), figsize=(3 * len(secilen), 9.2), squeeze=False)
    for c, (j, etiket) in enumerate(secilen):
        x = X[TEST["ti"][j]]
        cam = gradcam_haritasi(SON["model"], x.astype("float32"))
        isi = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        ax[0, c].imshow(x); ax[0, c].set_title(f"{etiket}: IoU {TEST['iou_unet'][j]:.2f}", fontsize=9)
        ax[1, c].imshow(kaplama(x, TEST["p_unet"][j] > THRESHOLD, (255, 0, 0)))
        ax[2, c].imshow((0.55 * x + 0.45 * isi).astype(np.uint8))
        for r in range(3):
            ax[r, c].axis("off")
    for r, ad in enumerate(["Görüntü", "U-Net tahmini", "Grad-CAM"]):
        ax[r, 0].text(-0.08, 0.5, ad, transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle("Grad-CAM: model hangi bölgelere bakarak 'insan' dedi (kırmızı = yüksek katkı)")
    kaydet("gradcam.png")


if not HIZLI:
    gradcam_calistir()

# %% [markdown]
# ## 16. Paketle
# `ciktilar.zip` (grafikler, tablolar, altın test dosyaları, `person_seg.tflite`) ve `person_seg.tflite` ayrıca
# indirilir. Kaggle'da "Save Version → Save & Run All" ile çalıştırırsan bu dosyalar "Output" sekmesinde kalır.

# %%
def paketle():
    shutil.copy(OUT / "person_seg.tflite", OUT.parent / "person_seg.tflite")
    return shutil.make_archive(str(OUT.parent / "ciktilar"), "zip", OUT)


print("Paket:", paketle())
print("HIZLI mod: yalnızca hızlı model üretildi, test kümesine dokunulmadı." if HIZLI else "Tam eğitim tamamlandı.")

# %% [markdown]
# ### Değerlendirme denetimleri (bölüm 11–16'dan önce yazıldı)

# %%
import zipfile

# Saf işlevler
_c = piksel_karisiklik(np.array([[[1, 0], [1, 0]]]), np.array([[[1, 1], [0, 0]]]))
assert _c.tolist() == [[1, 1], [1, 1]]                       # [[TN, FP], [FN, TP]]
_s = olcut_satiri("mükemmel", Y[:4], Y[:4])
assert all(_s[k] == 1.0 for k in ["iou", "dice", "piksel_dogrulugu", "precision", "recall"])
_d = dilim_tablosu(np.arange(9) / 9, np.arange(9), "ozellik")
assert list(_d["dilim"]) == ["düşük", "orta", "yüksek"] and (_d["goruntu_sayisi"] == 3).all()
assert _d["ort_iou"].is_monotonic_increasing
_h = gradcam_haritasi(SON["model"], X[0].astype("float32"))
assert _h.shape == (224, 224) and 0.0 <= float(_h.min()) and float(_h.max()) <= 1.0

# Tam eğitim çıktıları (HIZLI modda test kümesine dokunulmaz)
if HIZLI:
    print("HIZLI mod: test, grafik ve analiz denetimleri atlandı")
else:
    for _ad in ["test_sonuclari.csv", "egitim_egrileri.png", "asiri_ogrenme.png", "karisiklik_matrisi.png",
                "pr_egrisi.png", "en_iyi_5.png", "en_kotu_5.png", "hata_analizi.csv", "hata_analizi.png",
                "en_kotu_20.csv", "en_kotu_20.png", "gradcam.png"]:
        assert (OUT / _ad).exists(), f"{_ad} yazılmadı"
    _t = pd.read_csv(OUT / "test_sonuclari.csv")
    assert list(_t.columns) == ["yontem", "iou", "dice", "piksel_dogrulugu", "precision", "recall"]
    assert len(_t) == 3 and _t.iloc[:, 1:].apply(lambda s: s.between(0, 1).all()).all()
    assert set(SON["modeller"]) == {"artirmali", "artirmasiz"}

# Paket
assert (OUT.parent / "person_seg.tflite").exists()
_ad_listesi = zipfile.ZipFile(OUT.parent / "ciktilar.zip").namelist()
assert "person_seg.tflite" in _ad_listesi and "altin/altin.json" in _ad_listesi
assert not any(a.startswith("gecici") for a in _ad_listesi)
print("Değerlendirme denetimleri geçti")
