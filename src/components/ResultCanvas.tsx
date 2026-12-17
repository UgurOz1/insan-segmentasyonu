import {
  Blur,
  Canvas,
  ColorMatrix,
  Group,
  Image,
  Mask,
  Rect,
  useImage,
  type CanvasRef,
  type SkImage,
} from '@shopify/react-native-skia';
import type { RefObject } from 'react';

import { blurRadius, featherRadius, fitRect, type BlurLevel } from '@/segmentation/pixels';

export type ViewMode = 'orijinal' | 'maske' | 'bulanik' | 'renk' | 'siyahbeyaz';

/** Doygunluğu sıfırlayan renk matrisi (siyah-beyaz). */
const GRI_TON = [
  0.299, 0.587, 0.114, 0, 0,
  0.299, 0.587, 0.114, 0, 0,
  0.299, 0.587, 0.114, 0, 0,
  0, 0, 0, 1, 0,
];

type Props = {
  uri: string;
  maskImage: SkImage;
  mode: ViewMode;
  blur: BlurLevel;
  /** "renk" modunda arka planın rengi. */
  color: string;
  width: number;
  height: number;
  canvasRef?: RefObject<CanvasRef | null>;
};

/** Orijinal, ham maske ya da insan net / arka plan değiştirilmiş görünümü çizer. */
export function ResultCanvas({ uri, maskImage, mode, blur, color, width, height, canvasRef }: Props) {
  const foto = useImage(uri);
  if (!foto) {
    return <Canvas style={{ width, height }} />;
  }
  const r = fitRect(foto.width(), foto.height(), width, height);
  const resim = (
    <Image image={foto} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill" />
  );
  const maske = (
    <Image image={maskImage} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill" />
  );
  const arkaPlanModu = mode === 'bulanik' || mode === 'renk' || mode === 'siyahbeyaz';

  return (
    <Canvas ref={canvasRef} style={{ width, height }}>
      {mode === 'orijinal' && resim}
      {mode === 'maske' && maske}
      {arkaPlanModu && (
        <Group>
          {mode === 'bulanik' && (
            <Group layer>
              {resim}
              <Blur blur={blurRadius(blur, r.width)} />
            </Group>
          )}
          {mode === 'renk' && (
            <Rect x={r.x} y={r.y} width={r.width} height={r.height} color={color} />
          )}
          {mode === 'siyahbeyaz' && (
            <Image image={foto} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill">
              <ColorMatrix matrix={GRI_TON} />
            </Image>
          )}
          <Mask
            mode="alpha"
            mask={
              <Group layer>
                {maske}
                <Blur blur={featherRadius(r.width)} />
              </Group>
            }>
            {resim}
          </Mask>
        </Group>
      )}
    </Canvas>
  );
}
