/** Eğitimdeki eşikle aynı: olasılık bu değerden büyükse piksel "insan" sayılır. */
export const THRESHOLD = 0.5;

/** Modelin girdi kenar uzunluğu (224×224). */
export const MODEL_SIZE = 224;

/** Fotoğrafın uzun kenarı için üst sınır (bellek ve hız için). */
export const MAX_SIDE = 1280;

/**
 * RGBA baytlarını modelin girdisine çevirir: RGB sırası, 0–255 değerleri olduğu gibi.
 * Normalizasyon (x / 127.5 - 1) modelin içindedir, burada yapılmaz.
 */
export function rgbaToModelInput(rgba: Uint8Array, size: number): Float32Array {
  const piksel = size * size;
  if (rgba.length !== piksel * 4) {
    throw new Error(`RGBA uzunluğu ${rgba.length}, beklenen ${piksel * 4}`);
  }
  const cikti = new Float32Array(piksel * 3);
  for (let i = 0; i < piksel; i++) {
    cikti[i * 3] = rgba[i * 4];
    cikti[i * 3 + 1] = rgba[i * 4 + 1];
    cikti[i * 3 + 2] = rgba[i * 4 + 2];
  }
  return cikti;
}

/** Olasılıkları RGBA maskeye çevirir: insan = beyaz opak, diğer = tamamen saydam. */
export function maskToRgba(prob: Float32Array, threshold: number = THRESHOLD): Uint8Array {
  const cikti = new Uint8Array(prob.length * 4);
  for (let i = 0; i < prob.length; i++) {
    if (prob[i] > threshold) {
      cikti.fill(255, i * 4, i * 4 + 4);
    }
  }
  return cikti;
}

/** İnsan olarak işaretlenen piksellerin oranı (0–1). */
export function personRatio(prob: Float32Array, threshold: number = THRESHOLD): number {
  if (prob.length === 0) {
    return 0;
  }
  let say = 0;
  for (let i = 0; i < prob.length; i++) {
    if (prob[i] > threshold) {
      say++;
    }
  }
  return say / prob.length;
}

/** Uzun kenarı `max` pikselle sınırlar, en-boy oranını korur; küçük görüntü değişmez. */
export function limitSize(
  width: number,
  height: number,
  max: number = MAX_SIDE,
): { width: number; height: number } {
  const olcek = Math.min(1, max / Math.max(width, height));
  return { width: Math.round(width * olcek), height: Math.round(height * olcek) };
}

export type Rect = { x: number; y: number; width: number; height: number };

/** Görüntüyü kutuya oranını bozmadan sığdırır ve ortalar. */
export function fitRect(
  imgW: number,
  imgH: number,
  boxW: number,
  boxH: number,
): Rect {
  const olcek = Math.min(boxW / imgW, boxH / imgH);
  const width = imgW * olcek;
  const height = imgH * olcek;
  return { x: (boxW - width) / 2, y: (boxH - height) / 2, width, height };
}

export type BlurLevel = 'hafif' | 'orta' | 'guclu';

const BLUR_DIVISOR: Record<BlurLevel, number> = { hafif: 80, orta: 40, guclu: 20 };

/** Arka plan bulanıklık yarıçapı (piksel): görüntü genişliğiyle orantılı, en az 4. */
export function blurRadius(level: BlurLevel, width: number): number {
  return Math.max(4, Math.round(width / BLUR_DIVISOR[level]));
}

/** Maske kenarı yumuşatma yarıçapı (piksel): görüntü genişliğiyle orantılı, en az 1. */
export function featherRadius(width: number): number {
  return Math.max(1, Math.round(width / 200));
}
