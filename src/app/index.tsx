import * as ImagePicker from 'expo-image-picker';
import { useRouter } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { ActivityIndicator, Alert, Linking, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Dugme } from '@/components/Dugme';
import { HeroDemo } from '@/components/HeroDemo';
import { Zemin } from '@/components/Zemin';
import { useSegModel } from '@/model/ModelProvider';
import { renk, yaricap } from '@/theme';

const OZELLIKLER = ['Cihaz üzerinde', 'İnternetsiz', 'Test IoU 0,91'];

export default function Index() {
  const router = useRouter();
  const plugin = useSegModel();
  const hazir = plugin.state === 'loaded';
  const { width } = useWindowDimensions();

  function izinReddedildi(ne: string) {
    Alert.alert(`${ne} izni gerekli`, 'Ayarlar’dan izin verebilirsiniz.', [
      { text: 'Vazgeç', style: 'cancel' },
      { text: 'Ayarlar’ı aç', onPress: () => Linking.openSettings() },
    ]);
  }

  async function sec(kaynak: 'kamera' | 'galeri') {
    const izin =
      kaynak === 'kamera'
        ? await ImagePicker.requestCameraPermissionsAsync()
        : await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!izin.granted) {
      izinReddedildi(kaynak === 'kamera' ? 'Kamera' : 'Fotoğraf');
      return;
    }
    const sonuc =
      kaynak === 'kamera'
        ? await ImagePicker.launchCameraAsync({ mediaTypes: ['images'] })
        : await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'] });
    if (sonuc.canceled || sonuc.assets.length === 0) {
      return;
    }
    router.push({ pathname: '/sonuc', params: { uri: sonuc.assets[0].uri } });
  }

  return (
    <View style={styles.kok}>
      <StatusBar style="light" />
      <Zemin />
      <SafeAreaView style={styles.kap}>
        <View style={styles.ust}>
          <View style={styles.rozet}>
            <View style={styles.nokta} />
            <Text style={styles.rozetYazi}>Cihaz üzerinde yapay zekâ</Text>
          </View>

          <View style={styles.vitrin}>
            <HeroDemo width={width - 40} />
          </View>

          <View style={styles.baslikKutu}>
            <Text style={styles.baslik}>İnsan{'\n'}Segmentasyonu</Text>
            <Text style={styles.alt}>
              Fotoğraftaki insanı bulur, arka planı bulanıklaştırır ya da değiştirir.
            </Text>
          </View>

          <View style={styles.cipler}>
            {OZELLIKLER.map((o) => (
              <View key={o} style={styles.cip}>
                <Text style={styles.cipYazi}>{o}</Text>
              </View>
            ))}
          </View>
        </View>

        <View style={styles.alt2}>
          {plugin.state === 'loading' && (
            <View style={styles.durum}>
              <ActivityIndicator color={renk.soluk} />
              <Text style={styles.durumYazi}>Model yükleniyor…</Text>
            </View>
          )}
          {plugin.state === 'error' && (
            <Text style={styles.hata}>Model yüklenemedi: {String(plugin.error)}</Text>
          )}
          <Dugme ad="Fotoğraf Çek" simge="camera.fill" disabled={!hazir} onPress={() => sec('kamera')} />
          <Dugme
            ad="Galeriden Seç"
            simge="photo.on.rectangle"
            tur="ikincil"
            disabled={!hazir}
            onPress={() => sec('galeri')}
          />
          <Text style={styles.dipnot}>U-Net · MobileNetV2 · TensorFlow Lite</Text>
        </View>
      </SafeAreaView>
    </View>
  );
}

const styles = StyleSheet.create({
  kok: { flex: 1, backgroundColor: renk.zemin },
  kap: { flex: 1, paddingHorizontal: 20, justifyContent: 'space-between' },
  ust: { gap: 18, paddingTop: 8 },
  rozet: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    alignSelf: 'flex-start',
    backgroundColor: renk.yuzey,
    borderWidth: 1,
    borderColor: renk.cizgi,
    paddingVertical: 6,
    paddingHorizontal: 12,
    borderRadius: yaricap.buyuk,
  },
  nokta: { width: 7, height: 7, borderRadius: 4, backgroundColor: '#3DDC97' },
  rozetYazi: { color: renk.yazi, fontSize: 13, fontWeight: '600' },
  vitrin: {
    borderRadius: 22,
    borderWidth: 1,
    borderColor: renk.cizgi,
    backgroundColor: renk.yuzey,
    shadowColor: renk.vurgu,
    shadowOpacity: 0.35,
    shadowRadius: 24,
    shadowOffset: { width: 0, height: 10 },
  },
  baslikKutu: { gap: 8 },
  baslik: { fontSize: 36, lineHeight: 41, fontWeight: '800', color: renk.yazi, letterSpacing: -0.5 },
  alt: { fontSize: 15, lineHeight: 22, color: renk.soluk },
  cipler: { flexDirection: 'row', gap: 8, flexWrap: 'wrap' },
  cip: {
    backgroundColor: renk.yuzey,
    borderWidth: 1,
    borderColor: renk.cizgi,
    paddingVertical: 6,
    paddingHorizontal: 11,
    borderRadius: yaricap.buyuk,
  },
  cipYazi: { color: renk.soluk, fontSize: 12, fontWeight: '600' },
  alt2: { gap: 12, paddingBottom: 8 },
  durum: { flexDirection: 'row', gap: 8, justifyContent: 'center', alignItems: 'center' },
  durumYazi: { color: renk.soluk },
  hata: { color: renk.hata, textAlign: 'center' },
  dipnot: { textAlign: 'center', color: renk.soluk, fontSize: 12, opacity: 0.7, marginTop: 2 },
});
