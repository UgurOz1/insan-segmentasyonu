import { Blur, Canvas, Group, Image, Mask, useImage, type SkImage } from '@shopify/react-native-skia';

import { fitRect } from '@/segmentation/pixels';

export type ViewMode = 'orijinal' | 'maske' | 'bulanik';

type Props = {
  uri: string;
  maskImage: SkImage;
  mode: ViewMode;
  width: number;
  height: number;
};

/** Orijinal, ham maske ya da "insan net, arka plan bulanık" görünümünü çizer. */
export function ResultCanvas({ uri, maskImage, mode, width, height }: Props) {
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
            <Blur blur={Math.max(8, r.width / 40)} />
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
