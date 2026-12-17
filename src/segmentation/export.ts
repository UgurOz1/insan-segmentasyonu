import { ImageFormat, type CanvasRef } from '@shopify/react-native-skia';
import { File, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import type { RefObject } from 'react';

import type { Rect } from './pixels';

/**
 * Ekrandaki sonucu (yalnızca fotoğraf alanı) JPEG olarak kaydeder ve paylaşma ekranını açar.
 * iOS paylaşma ekranında "Görüntüyü Kaydet" seçeneği vardır; ayrı bir galeri izni gerekmez.
 */
export async function saveAndShare(canvasRef: RefObject<CanvasRef | null>, alan: Rect): Promise<void> {
  const tuval = canvasRef.current;
  if (!tuval) {
    throw new Error('Çizim alanı hazır değil');
  }
  const goruntu = await tuval.makeImageSnapshotAsync(alan);
  const dosya = new File(Paths.cache, `insan-seg-${Date.now()}.jpg`);
  dosya.write(goruntu.encodeToBytes(ImageFormat.JPEG, 92));
  if (!(await Sharing.isAvailableAsync())) {
    throw new Error('Bu cihazda paylaşma kullanılamıyor');
  }
  await Sharing.shareAsync(dosya.uri);
}
