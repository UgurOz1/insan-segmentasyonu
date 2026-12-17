import { useLocalSearchParams, useRouter } from 'expo-router';
import type { CanvasRef } from '@shopify/react-native-skia';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, Pressable, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { ResultCanvas, type ViewMode } from '@/components/ResultCanvas';
import { useSegModel } from '@/model/ModelProvider';
import { saveAndShare } from '@/segmentation/export';
import { fitRect, type BlurLevel } from '@/segmentation/pixels';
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
  { id: 'renk', ad: 'Renk' },
  { id: 'siyahbeyaz', ad: 'S-B' },
];

const RENKLER = ['#208AEF', '#1DB954', '#F5A623', '#E5484D', '#111111', '#FFFFFF'];

const DUZEYLER: { id: BlurLevel; ad: string }[] = [
  { id: 'hafif', ad: 'Hafif' },
  { id: 'orta', ad: 'Orta' },
  { id: 'guclu', ad: 'Güçlü' },
];

function Segment<T extends string>({
  secenekler,
  secili,
  onSec,
}: {
  secenekler: { id: T; ad: string }[];
  secili: T;
  onSec: (id: T) => void;
}) {
  return (
    <View style={styles.segment}>
      {secenekler.map((m) => (
        <Pressable
          key={m.id}
          onPress={() => onSec(m.id)}
          style={[styles.segmentOge, secili === m.id && styles.segmentAktif]}>
          <Text style={secili === m.id ? styles.segmentAktifYazi : styles.segmentYazi}>{m.ad}</Text>
        </Pressable>
      ))}
    </View>
  );
}

export default function Sonuc() {
  const { uri } = useLocalSearchParams<{ uri: string }>();
  const router = useRouter();
  const plugin = useSegModel();
  const { width } = useWindowDimensions();
  const [durum, setDurum] = useState<State>({ tip: 'yukleniyor' });
  const [mod, setMod] = useState<ViewMode>('bulanik');
  const [duzey, setDuzey] = useState<BlurLevel>('orta');
  const [renk, setRenk] = useState(RENKLER[0]);
  const [karsilastir, setKarsilastir] = useState(false);
  const [kaydediliyor, setKaydediliyor] = useState(false);
  const tuval = useRef<CanvasRef>(null);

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

  const kutuYuksek = Math.round(width * 1.15);

  async function kaydet(foto: PreparedImage) {
    setKaydediliyor(true);
    try {
      await saveAndShare(tuval, fitRect(foto.width, foto.height, width, kutuYuksek));
    } catch (e) {
      Alert.alert('Kaydedilemedi', e instanceof Error ? e.message : String(e));
    } finally {
      setKaydediliyor(false);
    }
  }

  return (
    <SafeAreaView style={styles.kap}>
      {durum.tip === 'yukleniyor' && (
        <View style={styles.orta}>
          <ActivityIndicator size="large" color="#208AEF" />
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
            mode={karsilastir ? 'orijinal' : mod}
            blur={duzey}
            color={renk}
            canvasRef={tuval}
            width={width}
            height={kutuYuksek}
          />
          {durum.sonuc.ratio < NO_PERSON_RATIO && (
            <Text style={styles.uyari}>İnsan bulunamadı</Text>
          )}
          <View style={styles.kontroller}>
            <Segment secenekler={MODLAR} secili={mod} onSec={setMod} />
            {mod === 'bulanik' && <Segment secenekler={DUZEYLER} secili={duzey} onSec={setDuzey} />}
            {mod === 'renk' && (
              <View style={styles.renkSatiri}>
                {RENKLER.map((r) => (
                  <Pressable
                    key={r}
                    onPress={() => setRenk(r)}
                    style={[styles.renkNokta, { backgroundColor: r }, renk === r && styles.renkSecili]}
                  />
                ))}
              </View>
            )}
            <View style={styles.eylemler}>
              <Pressable
                style={styles.eylem}
                onPressIn={() => setKarsilastir(true)}
                onPressOut={() => setKarsilastir(false)}>
                <Text style={styles.eylemYazi}>Orijinal (basılı tut)</Text>
              </Pressable>
              <Pressable
                style={[styles.eylem, kaydediliyor && styles.pasif]}
                disabled={kaydediliyor}
                onPress={() => kaydet(durum.foto)}>
                <Text style={styles.eylemYazi}>{kaydediliyor ? 'Hazırlanıyor…' : 'Kaydet / Paylaş'}</Text>
              </Pressable>
            </View>
          </View>
          <View style={styles.kart}>
            <View style={styles.kartHucre}>
              <Text style={styles.deger}>{durum.sonuc.inferenceMs} ms</Text>
              <Text style={styles.etiket}>Model</Text>
            </View>
            <View style={styles.kartHucre}>
              <Text style={styles.deger}>{durum.toplamMs} ms</Text>
              <Text style={styles.etiket}>Toplam</Text>
            </View>
            <View style={styles.kartHucre}>
              <Text style={styles.deger}>%{(durum.sonuc.ratio * 100).toFixed(1)}</Text>
              <Text style={styles.etiket}>İnsan</Text>
            </View>
          </View>
        </>
      )}
      <Pressable style={styles.geri} onPress={() => router.back()}>
        <Text style={styles.geriYazi}>Yeni fotoğraf</Text>
      </Pressable>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  kap: { flex: 1, backgroundColor: '#fff', gap: 12 },
  orta: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12, padding: 24 },
  bilgi: { textAlign: 'center', fontSize: 14, color: '#333' },
  hata: { fontSize: 15, color: '#B00020', textAlign: 'center' },
  uyari: { textAlign: 'center', fontSize: 16, fontWeight: '600', color: '#B00020' },
  kontroller: { gap: 8, alignItems: 'center' },
  segment: { flexDirection: 'row', backgroundColor: '#F0F0F0', borderRadius: 12, padding: 3 },
  segmentOge: { paddingVertical: 8, paddingHorizontal: 12, borderRadius: 10 },
  segmentAktif: { backgroundColor: '#208AEF' },
  segmentYazi: { color: '#222' },
  segmentAktifYazi: { color: '#fff', fontWeight: '600' },
  renkSatiri: { flexDirection: 'row', gap: 12 },
  renkNokta: { width: 28, height: 28, borderRadius: 14, borderWidth: 1, borderColor: '#D0D0D0' },
  renkSecili: { borderWidth: 3, borderColor: '#208AEF' },
  eylemler: { flexDirection: 'row', gap: 10 },
  eylem: { backgroundColor: '#E6F1FE', paddingVertical: 9, paddingHorizontal: 14, borderRadius: 10 },
  eylemYazi: { color: '#208AEF', fontWeight: '600' },
  pasif: { opacity: 0.4 },
  kart: {
    flexDirection: 'row',
    marginHorizontal: 24,
    paddingVertical: 12,
    backgroundColor: '#F7F8FA',
    borderRadius: 14,
  },
  kartHucre: { flex: 1, alignItems: 'center', gap: 2 },
  deger: { fontSize: 18, fontWeight: '700', color: '#111' },
  etiket: { fontSize: 12, color: '#777' },
  geri: { alignSelf: 'center', padding: 12, marginTop: 'auto' },
  geriYazi: { color: '#208AEF', fontSize: 16, fontWeight: '600' },
});
