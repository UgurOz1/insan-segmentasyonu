import { Blur, Canvas, Group, Image, Mask, useImage, type SkImage } from '@shopify/react-native-skia';

import { blurRadius, fitRect, type BlurLevel } from '@/segmentation/pixels';

export type ViewMode = 'orijinal' | 'maske' | 'bulanik';

type Props = {
  uri: string;
  maskImage: SkImage;
  mode: ViewMode;
  blur: BlurLevel;
  width: number;
  height: number;
};

/** Orijinal, ham maske ya da "insan net, arka plan bulanık" görünümünü çizer. */
export function ResultCanvas({ uri, maskImage, mode, blur, width, height }: Props) {
  const foto = useImage(uri);
  if (!foto) {
    return <Canvas style={{ width, height }} />;
  }
  const r = fitRect(foto.width(), foto.height(), width, height);

  return (
    <Canvas style={{ width, height }}>
      {mode === 'orijinal' && (
        <Image image={foto} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill" />
      )}
      {mode === 'maske' && (
        <Image
          image={maskImage}
          x={r.x}
          y={r.y}
          width={r.width}
          height={r.height}
          fit="fill"
        />
      )}
      {mode === 'bulanik' && (
        <Group>
          <Group layer>
            <Image image={foto} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill" />
            <Blur blur={blurRadius(blur, r.width)} />
          </Group>
          <Mask
            mode="alpha"
            mask={
              <Image image={maskImage} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill" />
            }>
            <Image image={foto} x={r.x} y={r.y} width={r.width} height={r.height} fit="fill" />
          </Mask>
        </Group>
      )}
    </Canvas>
  );
}
