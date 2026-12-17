import * as ImagePicker from 'expo-image-picker';
import { useRouter } from 'expo-router';
import { ActivityIndicator, Alert, Linking, Pressable, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { HeroDemo } from '@/components/HeroDemo';
import { useSegModel } from '@/model/ModelProvider';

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
    <SafeAreaView style={styles.kap}>
      <View style={styles.ust}>
        <View style={styles.rozet}>
          <Text style={styles.rozetYazi}>Cihaz üzerinde yapay zekâ</Text>
        </View>
        <HeroDemo width={width - 48} />
        <Text style={styles.baslik}>İnsan Segmentasyonu</Text>
        <Text style={styles.alt}>
          Fotoğraftaki insanı bulur, arka planı bulanıklaştırır. Her şey telefonunda çalışır, internet
          gerekmez.
        </Text>
      </View>

      <View style={styles.alt2}>
        {plugin.state === 'loading' && (
          <View style={styles.durum}>
            <ActivityIndicator />
            <Text style={styles.durumYazi}>Model yükleniyor…</Text>
          </View>
        )}
        {plugin.state === 'error' && (
          <Text style={styles.hata}>Model yüklenemedi: {String(plugin.error)}</Text>
        )}

        <Pressable
          style={({ pressed }) => [styles.dugme, !hazir && styles.pasif, pressed && styles.basili]}
          disabled={!hazir}
          onPress={() => sec('kamera')}>
          <Text style={styles.dugmeYazi}>Fotoğraf Çek</Text>
        </Pressable>
        <Pressable
          style={({ pressed }) => [
            styles.dugme,
            styles.ikincil,
            !hazir && styles.pasif,
            pressed && styles.basili,
          ]}
          disabled={!hazir}
          onPress={() => sec('galeri')}>
          <Text style={[styles.dugmeYazi, styles.ikincilYazi]}>Galeriden Seç</Text>
        </Pressable>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  kap: { flex: 1, backgroundColor: '#fff', paddingHorizontal: 24, justifyContent: 'space-between' },
  ust: { flex: 1, justifyContent: 'center', gap: 12 },
  rozet: {
    alignSelf: 'flex-start',
    backgroundColor: '#E6F1FE',
    paddingVertical: 4,
    paddingHorizontal: 12,
    borderRadius: 12,
  },
  rozetYazi: { color: '#208AEF', fontSize: 13, fontWeight: '600' },
  baslik: { fontSize: 34, fontWeight: '800', color: '#111' },
  alt: { fontSize: 16, lineHeight: 23, color: '#555' },
  alt2: { gap: 12, paddingBottom: 24 },
  durum: { flexDirection: 'row', gap: 8, justifyContent: 'center', alignItems: 'center' },
  durumYazi: { color: '#555' },
  hata: { color: '#B00020', textAlign: 'center' },
  dugme: { backgroundColor: '#208AEF', paddingVertical: 17, borderRadius: 14, alignItems: 'center' },
  ikincil: { backgroundColor: '#E6F1FE' },
  pasif: { opacity: 0.4 },
  basili: { opacity: 0.75 },
  dugmeYazi: { color: '#fff', fontSize: 17, fontWeight: '600' },
  ikincilYazi: { color: '#208AEF' },
});
