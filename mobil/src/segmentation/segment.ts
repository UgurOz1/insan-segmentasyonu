import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import { AlphaType, ColorType, Skia, type SkImage } from '@shopify/react-native-skia';
import type { TensorflowModel } from 'react-native-fast-tflite';

import {
  MAX_SIDE,
  MODEL_SIZE,
  THRESHOLD,
  maskToRgba,
  personRatio,
  rgbaToModelInput,
} from './pixels';

export type PreparedImage = { uri: string; width: number; height: number };

export type SegmentResult = {
  /** 224×224, insan = beyaz opak, diğer = saydam. */
  maskImage: SkImage;
  /** İnsan piksellerinin oranı (0–1). */
  ratio: number;
  /** Yalnızca model çalışma süresi (ms). */
  inferenceMs: number;
};

/** Fotoğrafı uzun kenarı en çok 1280 px olacak şekilde küçültür (EXIF yönü uygulanır), JPEG kaydeder. */
export async function prepareImage(uri: string): Promise<PreparedImage> {
  const baglam = ImageManipulator.manipulate(uri, { maxWidth: MAX_SIDE, maxHeight: MAX_SIDE });
  const ref = await baglam.renderAsync();
  const sonuc = await ref.saveAsync({ format: SaveFormat.JPEG, compress: 0.9 });
  return { uri: sonuc.uri, width: sonuc.width, height: sonuc.height };
}

/** Hazırlanmış fotoğraftan insan maskesi üretir. Model girdisi: 224×224 RGB, 0–255 float32. */
export async function segment(uri: string, model: TensorflowModel): Promise<SegmentResult> {
  const kucuk = await ImageManipulator.manipulate(uri)
    .resize({ width: MODEL_SIZE, height: MODEL_SIZE })
    .renderAsync();
  const kayit = await kucuk.saveAsync({ format: SaveFormat.PNG });

  const veri = await Skia.Data.fromURI(kayit.uri);
  const resim = Skia.Image.MakeImageFromEncoded(veri);
  if (!resim) {
    throw new Error('Fotoğraf çözülemedi');
  }
  const rgba = resim.readPixels(0, 0, {
    width: MODEL_SIZE,
    height: MODEL_SIZE,
    colorType: ColorType.RGBA_8888,
    alphaType: AlphaType.Unpremul,
  });
  if (!(rgba instanceof Uint8Array)) {
    throw new Error('Piksel verisi okunamadı');
  }

  const girdi = rgbaToModelInput(rgba, MODEL_SIZE);
  const baslangic = Date.now();
  const cikti = await model.run([girdi.buffer as ArrayBuffer]);
  const inferenceMs = Date.now() - baslangic;

  const olasilik = new Float32Array(cikti[0]);
  if (olasilik.length !== MODEL_SIZE * MODEL_SIZE) {
    throw new Error(`Model çıktısı ${olasilik.length} eleman, beklenen ${MODEL_SIZE * MODEL_SIZE}`);
  }

  const maskeBaytlari = maskToRgba(olasilik, THRESHOLD);
  const maskImage = Skia.Image.MakeImage(
    {
      width: MODEL_SIZE,
      height: MODEL_SIZE,
      colorType: ColorType.RGBA_8888,
      alphaType: AlphaType.Unpremul,
    },
    Skia.Data.fromBytes(maskeBaytlari),
    MODEL_SIZE * 4,
  );
  if (!maskImage) {
    throw new Error('Maske görüntüsü oluşturulamadı');
  }

  return { maskImage, ratio: personRatio(olasilik, THRESHOLD), inferenceMs };
}
