import {
  featherRadius,
  blurRadius,
  fitRect,
  limitSize,
  maskToRgba,
  personRatio,
  rgbaToModelInput,
} from '@/segmentation/pixels';

describe('rgbaToModelInput', () => {
  test('alfa kanalını atar ve 0-255 değerlerini olduğu gibi korur', () => {
    const cikti = rgbaToModelInput(new Uint8Array([255, 0, 10, 255]), 1);
    expect(Array.from(cikti)).toEqual([255, 0, 10]);
    expect(cikti).toBeInstanceOf(Float32Array);
  });

  test('piksel sırası RGB, satır satır korunur', () => {
    const cikti = rgbaToModelInput(new Uint8Array([1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255]), 2);
    expect(Array.from(cikti)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  });

  test('uzunluk size*size*4 değilse hata verir', () => {
    expect(() => rgbaToModelInput(new Uint8Array(3), 1)).toThrow();
  });
});

describe('maskToRgba', () => {
  test('eşiğin üstü beyaz opak, altı tamamen saydam olur', () => {
    const cikti = maskToRgba(new Float32Array([0.9, 0.1]));
    expect(Array.from(cikti)).toEqual([255, 255, 255, 255, 0, 0, 0, 0]);
  });

  test('tam eşik değeri insan sayılmaz', () => {
    expect(Array.from(maskToRgba(new Float32Array([0.5])))).toEqual([0, 0, 0, 0]);
  });

  test('özel eşik uygulanır', () => {
    expect(Array.from(maskToRgba(new Float32Array([0.6]), 0.7))).toEqual([0, 0, 0, 0]);
  });
});

describe('personRatio', () => {
  test('eşiğin üstündeki piksellerin oranını verir', () => {
    expect(personRatio(new Float32Array([0.9, 0.1, 0.6, 0.4]))).toBe(0.5);
  });

  test('boş dizide 0 döner', () => {
    expect(personRatio(new Float32Array([]))).toBe(0);
  });
});

describe('limitSize', () => {
  test('büyük fotoğrafın uzun kenarını 1280 pikselle sınırlar', () => {
    expect(limitSize(4032, 3024)).toEqual({ width: 1280, height: 960 });
  });

  test('dikey fotoğrafta da uzun kenar sınırlanır', () => {
    expect(limitSize(3024, 4032)).toEqual({ width: 960, height: 1280 });
  });

  test('küçük fotoğraf değişmez', () => {
    expect(limitSize(800, 600)).toEqual({ width: 800, height: 600 });
  });
});

describe('fitRect', () => {
  test('dikey görüntüyü kareye ortalayarak sığdırır', () => {
    expect(fitRect(100, 200, 300, 300)).toEqual({ x: 75, y: 0, width: 150, height: 300 });
  });

  test('yatay görüntüyü dikey kutuya sığdırır', () => {
    expect(fitRect(200, 100, 100, 300)).toEqual({ x: 0, y: 125, width: 100, height: 50 });
  });
});

describe('blurRadius', () => {
  test('güçlü düzey, hafiften büyüktür', () => {
    expect(blurRadius('guclu', 400)).toBeGreaterThan(blurRadius('hafif', 400));
  });

  test('yarıçap görüntü genişliğiyle orantılı artar', () => {
    expect(blurRadius('orta', 800)).toBeGreaterThan(blurRadius('orta', 400));
  });

  test('en az 4 piksel', () => {
    expect(blurRadius('hafif', 10)).toBe(4);
  });
});

describe('featherRadius', () => {
  test('geniş görüntüde daha büyük yumuşatma', () => {
    expect(featherRadius(1200)).toBeGreaterThan(featherRadius(400));
  });

  test('en az 1 piksel', () => {
    expect(featherRadius(10)).toBe(1);
  });
});
