# Derin Öğrenme ile İnsan Segmentasyonu ve Arka Plan Bulanıklaştırma Mobil Uygulaması

Giresun Üniversitesi, Bilgisayar Mühendisliği, Bilgisayarla Görü ve Görüntü İşleme dersi final projesi.
Öğrenci: Uğur ÖZCAN (230706065)

Bir fotoğraftaki insanı piksel düzeyinde ayıran (ikili semantik segmentasyon) ve arka planı bulanıklaştıran ya da başka bir renkle değiştiren, internet bağlantısı olmadan iPhone üzerinde çalışan bir uygulama. Model Kaggle'da eğitildi, TensorFlow Lite biçimine çevrildi ve Expo (React Native) uygulamasının içine gömüldü.

Ayrıntılı anlatım için rapora bakın: [rapor_sablon.pdf](rapor_sablon.pdf) (Word sürümü: [rapor_sablon.docx](rapor_sablon.docx)).

## Sonuçlar

| Ölçüt | Değer |
| --- | --- |
| Model | U-Net, ImageNet ağırlıklı MobileNetV2 kodlayıcı, 5.417.105 parametre |
| Veri seti | Supervisely Filtered Segmentation Person Dataset (Kaggle), 2.667 görüntü |
| Bölme | 1.867 eğitim / 400 doğrulama / 400 test (dHash ile gruplanarak, veri sızıntısı önlenerek) |
| Test IoU (U-Net) | 0,9065 |
| Test IoU (TFLite float16) | 0,9067 |
| Test IoU (temel yöntem GrabCut) | 0,4375 |
| Model dosyası | 10,83 MB (float16) |
| iPhone 11 (iOS 18) | model ≈ 270 ms, toplam ≈ 429 ms; uygulama boyutu 75,6 MB; internetsiz çalışır |

Sınırlılıklar raporda ölçümlerle verilmiştir. Özellikle eğitim dağılımının dışındaki veride (COCO val2017) başarı belirgin düşer (tüm grup IoU 0,461; küçük kişilerde 0,235).

## Klasör yapısı

| Yol | İçerik |
| --- | --- |
| `notebook/` | Veri hazırlama, eğitim, değerlendirme, Grad-CAM ve TFLite dönüşümü (`insan_segmentasyonu.py` ve `.ipynb`, Kaggle'da çalıştırılır) |
| `ciktilar/` | Notebook çıktıları: sonuç tabloları (CSV), grafikler, bölme dosyası, eğitim bilgisi ve `person_seg.tflite` |
| `rapor/` | COCO veri kayması testi (`coco_kayma.py`, `kayma_testi.py`) ve sonuçları |
| `mobil/` | Expo / React Native iPhone uygulaması |
| `rapor_sablon.pdf`, `rapor_sablon.docx` | Final raporu |

## Model arayüzü

- Girdi: `[1, 224, 224, 3]`, `float32`, RGB sırası, 0–255 arası değerler. Normalizasyon (`x / 127,5 − 1`) modelin içindedir.
- Çıktı: `[1, 224, 224, 1]`, `float32`, insan olma olasılığı. Eşik 0,5.
- Rastgele tohum: 42.

## Çalıştırma

**Eğitim (Kaggle).** `notebook/insan_segmentasyonu.py` dosyasını Kaggle notebook'una yükleyin, veri setini ekleyin ve çalıştırın. Çıktılar `ciktilar/` klasöründekilere karşılık gelir. Eğitim 2 × Tesla T4 GPU ile yaklaşık 7,7 dakika sürdü. Sürümler: Python 3.13, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.1.3, OpenCV 4.14.0, Albumentations 2.0.8.

**Mobil uygulama.**

```bash
cd mobil
npm install
npm test          # 18 birim test
npx expo lint
```

Uygulama yerel bir TFLite modülü (`react-native-fast-tflite`) kullandığı için Expo Go ile çalışmaz; EAS Build ile derlenmiş bir geliştirme ya da preview sürümü gerekir (`mobil/eas.json` içinde `development` ve `preview` profilleri vardır).

## Veri ve lisans notu

Eğitim verisi herkese açık Kaggle veri setidir (görüntü kaynağı Pexels). Ham veri seti bu depoda yoktur; yalnızca ondan türetilen tablolar, grafikler ve model bulunur. Rapor dosyalarında, açıklama amacıyla veri setinden ve COCO'dan alınmış az sayıda örnek görüntü yer alır. Mobil uygulama kodunun lisansı `mobil/LICENSE` dosyasındadır.
