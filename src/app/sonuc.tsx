import type { CanvasRef } from '@shopify/react-native-skia';
import { SymbolView } from 'expo-symbols';
import { useLocalSearchParams, useRouter } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Dugme } from '@/components/Dugme';
import { ResultCanvas, type ViewMode } from '@/components/ResultCanvas';
import { Segment } from '@/components/Segment';
import { Zemin } from '@/components/Zemin';
import { useSegModel } from '@/model/ModelProvider';
import { saveAndShare } from '@/segmentation/export';
import { fitRect, type BlurLevel } from '@/segmentation/pixels';
import { prepareImage, segment, type PreparedImage, type SegmentResult } from '@/segmentation/segment';
import { renk, yaricap } from '@/theme';

const NO_PERSON_RATIO = 0.01;
const KENAR = 16;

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

const DUZEYLER: { id: BlurLevel; ad: string }[] = [
  { id: 'hafif', ad: 'Hafif' },
  { id: 'orta', ad: 'Orta' },
  { id: 'guclu', ad: 'Güçlü' },
];

const RENKLER = ['#4C8DFF', '#3DDC97', '#FFB84C', '#FF6B6B', '#111111', '#FFFFFF'];

function Istatistik({ deger, etiket }: { deger: string; etiket: string }) {
  return (
    <View style={styles.istat}>
      <Text style={styles.istatDeger}>{deger}</Text>
      <Text style={styles.istatEtiket}>{etiket}</Text>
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
  const [secilenRenk, setSecilenRenk] = useState(RENKLER[0]);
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

  const kutuGenislik = width - 2 * KENAR;
  const kutuYuksek = Math.round(kutuGenislik * 1.08);

  async function kaydet(foto: PreparedImage) {
    setKaydediliyor(true);
    try {
      await saveAndShare(tuval, fitRect(foto.width, foto.height, kutuGenislik, kutuYuksek));
    } catch (e) {
      Alert.alert('Kaydedilemedi', e instanceof Error ? e.message : String(e));
    } finally {
      setKaydediliyor(false);
    }
  }

  return (
    <View style={styles.kok}>
      <StatusBar style="light" />
      <Zemin />
      <SafeAreaView style={styles.kap}>
        <View style={styles.baslikSatiri}>
          <Pressable style={styles.geri} onPress={() => router.back()} hitSlop={10}>
            <SymbolView name="chevron.left" size={18} tintColor={renk.yazi} />
          </Pressable>
          <Text style={styles.baslik}>Sonuç</Text>
          <View style={styles.geri} />
        </View>

        {durum.tip === 'yukleniyor' && (
          <View style={styles.orta}>
            <ActivityIndicator size="large" color={renk.vurgu} />
            <Text style={styles.bilgi}>Fotoğraf işleniyor…</Text>
          </View>
        )}

        {durum.tip === 'hata' && (
          <View style={styles.orta}>
            <Text style={styles.hata}>İşlem başarısız: {durum.mesaj}</Text>
          </View>
        )}

        {durum.tip === 'hazir' && (
          <ScrollView contentContainerStyle={styles.icerik} showsVerticalScrollIndicator={false}>
            <View style={[styles.foto, { width: kutuGenislik, height: kutuYuksek }]}>
              <ResultCanvas
                uri={durum.foto.uri}
                maskImage={durum.sonuc.maskImage}
                mode={karsilastir ? 'orijinal' : mod}
                blur={duzey}
                color={secilenRenk}
                canvasRef={tuval}
                width={kutuGenislik}
                height={kutuYuksek}
              />
              {durum.sonuc.ratio < NO_PERSON_RATIO && (
                <View style={styles.uyari}>
                  <Text style={styles.uyariYazi}>İnsan bulunamadı</Text>
                </View>
              )}
            </View>

            <View style={styles.panel}>
              <Segment secenekler={MODLAR} secili={mod} onSec={setMod} />

              <View style={styles.secenek}>
                {mod === 'bulanik' && <Segment secenekler={DUZEYLER} secili={duzey} onSec={setDuzey} />}
                {mod === 'renk' && (
                  <View style={styles.renkSatiri}>
                    {RENKLER.map((r) => (
                      <Pressable
                        key={r}
                        onPress={() => setSecilenRenk(r)}
                        style={[
                          styles.renkNokta,
                          { backgroundColor: r },
                          secilenRenk === r && styles.renkSecili,
                        ]}
                      />
                    ))}
                  </View>
                )}
                {(mod === 'orijinal' || mod === 'maske' || mod === 'siyahbeyaz') && (
                  <Text style={styles.ipucu}>
                    {mod === 'orijinal' && 'Çekilen fotoğraf, hiçbir işlem uygulanmadan.'}
                    {mod === 'maske' && 'Modelin bulduğu insan bölgesi (beyaz = insan).'}
                    {mod === 'siyahbeyaz' && 'İnsan renkli kalır, arka plan siyah-beyaz olur.'}
                  </Text>
                )}
              </View>

              <View style={styles.istatSatiri}>
                <Istatistik deger={`${durum.sonuc.inferenceMs} ms`} etiket="Model" />
                <View style={styles.ayirac} />
                <Istatistik deger={`${durum.toplamMs} ms`} etiket="Toplam" />
                <View style={styles.ayirac} />
                <Istatistik deger={`%${(durum.sonuc.ratio * 100).toFixed(1)}`} etiket="İnsan" />
              </View>

              <View style={styles.eylemler}>
                <Pressable
                  style={styles.basTut}
                  onPressIn={() => setKarsilastir(true)}
                  onPressOut={() => setKarsilastir(false)}>
                  <SymbolView name="eye" size={18} tintColor={renk.yazi} />
                  <Text style={styles.basTutYazi}>Orijinal (basılı tut)</Text>
                </Pressable>
              </View>
              <Dugme
                ad={kaydediliyor ? 'Hazırlanıyor…' : 'Kaydet / Paylaş'}
                simge="square.and.arrow.up"
                disabled={kaydediliyor}
                onPress={() => kaydet(durum.foto)}
              />
            </View>
          </ScrollView>
        )}
      </SafeAreaView>
    </View>
  );
}

const styles = StyleSheet.create({
  kok: { flex: 1, backgroundColor: renk.zemin },
  kap: { flex: 1 },
  baslikSatiri: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: KENAR,
    paddingVertical: 8,
  },
  geri: {
    width: 38,
    height: 38,
    borderRadius: 19,
    alignItems: 'center',
    justifyContent: 'center',
  },
  baslik: { color: renk.yazi, fontSize: 18, fontWeight: '700' },
  orta: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12, padding: 24 },
  bilgi: { color: renk.soluk, fontSize: 14 },
  hata: { color: renk.hata, textAlign: 'center', fontSize: 15 },
  icerik: { paddingHorizontal: KENAR, paddingBottom: 24, gap: 14 },
  foto: {
    borderRadius: yaricap.buyuk,
    overflow: 'hidden',
    backgroundColor: renk.yuzey,
    borderWidth: 1,
    borderColor: renk.cizgi,
  },
  uyari: {
    position: 'absolute',
    bottom: 12,
    alignSelf: 'center',
    backgroundColor: 'rgba(255,107,107,0.9)',
    paddingVertical: 6,
    paddingHorizontal: 14,
    borderRadius: yaricap.buyuk,
  },
  uyariYazi: { color: '#fff', fontWeight: '700' },
  panel: {
    gap: 14,
    backgroundColor: renk.yuzey,
    borderRadius: yaricap.buyuk,
    borderWidth: 1,
    borderColor: renk.cizgi,
    padding: 14,
  },
  secenek: { minHeight: 44, justifyContent: 'center' },
  ipucu: { color: renk.soluk, fontSize: 13, textAlign: 'center' },
  renkSatiri: { flexDirection: 'row', justifyContent: 'center', gap: 14 },
  renkNokta: { width: 30, height: 30, borderRadius: 15, borderWidth: 1, borderColor: renk.cizgi },
  renkSecili: { borderWidth: 3, borderColor: '#fff' },
  istatSatiri: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: renk.zemin,
    borderRadius: yaricap.orta,
    paddingVertical: 12,
    borderWidth: 1,
    borderColor: renk.cizgi,
  },
  istat: { flex: 1, alignItems: 'center', gap: 2 },
  istatDeger: { color: renk.yazi, fontSize: 18, fontWeight: '800' },
  istatEtiket: { color: renk.soluk, fontSize: 12 },
  ayirac: { width: 1, height: 28, backgroundColor: renk.cizgi },
  eylemler: { flexDirection: 'row' },
  basTut: {
    flex: 1,
    flexDirection: 'row',
    gap: 8,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 13,
    borderRadius: yaricap.kucuk,
    backgroundColor: renk.yuzey2,
    borderWidth: 1,
    borderColor: renk.cizgi,
  },
  basTutYazi: { color: renk.yazi, fontWeight: '600', fontSize: 15 },
});
