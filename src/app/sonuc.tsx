import { useLocalSearchParams, useRouter } from 'expo-router';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, useWindowDimensions, View } from 'react-native';

import { ResultCanvas, type ViewMode } from '@/components/ResultCanvas';
import { useSegModel } from '@/model/ModelProvider';
import { prepareImage, segment, type PreparedImage, type SegmentResult } from '@/segmentation/segment';

const NO_PERSON_RATIO = 0.01;

type State =
  | { tip: 'yukleniyor' }
  | { tip: 'hata'; mesaj: string }
  | { tip: 'hazir'; foto: PreparedImage; sonuc: SegmentResult; toplamMs: number };

const MODLAR: { id: ViewMode; ad: string }[] = [
  { id: 'orijinal', ad: 'Orijinal' },
  { id: 'maske', ad: 'Maske' },
  { id: 'bulanik', ad: 'Bulanık' },
];

export default function Sonuc() {
  const { uri } = useLocalSearchParams<{ uri: string }>();
  const router = useRouter();
  const plugin = useSegModel();
  const { width } = useWindowDimensions();
  const [durum, setDurum] = useState<State>({ tip: 'yukleniyor' });
  const [mod, setMod] = useState<ViewMode>('bulanik');

  useEffect(() => {
    if (plugin.state !== 'loaded' || !uri) {
      return;
    }
    let iptal = false;
    (async () => {
      try {
        const t0 = Date.now();
        const foto = await prepareImage(uri);
        const sonuc = await segment(foto.uri, plugin.model);
        if (!iptal) {
          setDurum({ tip: 'hazir', foto, sonuc, toplamMs: Date.now() - t0 });
        }
      } catch (e) {
        if (!iptal) {
          setDurum({ tip: 'hata', mesaj: e instanceof Error ? e.message : String(e) });
        }
      }
    })();
    return () => {
      iptal = true;
    };
  }, [uri, plugin.state, plugin]);

  const kutuYuksek = Math.round(width * 1.25);

  return (
    <View style={styles.container}>
      {durum.tip === 'yukleniyor' && (
        <View style={styles.orta}>
          <ActivityIndicator size="large" />
          <Text style={styles.bilgi}>Fotoğraf işleniyor…</Text>
        </View>
      )}
      {durum.tip === 'hata' && (
        <View style={styles.orta}>
          <Text style={styles.hata}>İşlem başarısız: {durum.mesaj}</Text>
        </View>
      )}
      {durum.tip === 'hazir' && (
        <>
          <ResultCanvas
            uri={durum.foto.uri}
            maskImage={durum.sonuc.maskImage}
            mode={mod}
            width={width}
            height={kutuYuksek}
          />
          {durum.sonuc.ratio < NO_PERSON_RATIO && (
            <Text style={styles.uyari}>İnsan bulunamadı</Text>
          )}
          <View style={styles.modlar}>
            {MODLAR.map((m) => (
              <Pressable
                key={m.id}
                onPress={() => setMod(m.id)}
                style={[styles.mod, mod === m.id && styles.modAktif]}>
                <Text style={mod === m.id ? styles.modAktifYazi : styles.modYazi}>{m.ad}</Text>
              </Pressable>
            ))}
          </View>
          <Text style={styles.bilgi}>
            Model: {durum.sonuc.inferenceMs} ms · Toplam: {durum.toplamMs} ms · İnsan: %
            {(durum.sonuc.ratio * 100).toFixed(1)}
          </Text>
        </>
      )}
      <Pressable style={styles.geri} onPress={() => router.back()}>
        <Text style={styles.geriYazi}>Yeni fotoğraf</Text>
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#fff', paddingTop: 48, gap: 12 },
  orta: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12, padding: 24 },
  bilgi: { textAlign: 'center', fontSize: 14, color: '#333' },
  hata: { fontSize: 15, color: '#B00020', textAlign: 'center' },
  uyari: { textAlign: 'center', fontSize: 16, fontWeight: '600', color: '#B00020' },
  modlar: { flexDirection: 'row', justifyContent: 'center', gap: 8 },
  mod: { paddingVertical: 8, paddingHorizontal: 16, borderRadius: 20, backgroundColor: '#EEE' },
  modAktif: { backgroundColor: '#208AEF' },
  modYazi: { color: '#222' },
  modAktifYazi: { color: '#fff', fontWeight: '600' },
  geri: { alignSelf: 'center', padding: 12, marginBottom: 24 },
  geriYazi: { color: '#208AEF', fontSize: 16 },
});
