import * as ImagePicker from 'expo-image-picker';
import { useRouter } from 'expo-router';
import { ActivityIndicator, Alert, Linking, Pressable, StyleSheet, Text, View } from 'react-native';

import { useSegModel } from '@/model/ModelProvider';

export default function Index() {
  const router = useRouter();
  const plugin = useSegModel();
  const hazir = plugin.state === 'loaded';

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
    <View style={styles.container}>
      <Text style={styles.baslik}>İnsan Segmentasyonu</Text>
      <Text style={styles.alt}>Arka planı bulanıklaştır</Text>

      {plugin.state === 'loading' && (
        <View style={styles.durum}>
          <ActivityIndicator />
          <Text>Model yükleniyor…</Text>
        </View>
      )}
      {plugin.state === 'error' && (
        <Text style={styles.hata}>Model yüklenemedi: {String(plugin.error)}</Text>
      )}

      <Pressable
        style={[styles.dugme, !hazir && styles.pasif]}
        disabled={!hazir}
        onPress={() => sec('kamera')}>
        <Text style={styles.dugmeYazi}>Fotoğraf Çek</Text>
      </Pressable>
      <Pressable
        style={[styles.dugme, !hazir && styles.pasif]}
        disabled={!hazir}
        onPress={() => sec('galeri')}>
        <Text style={styles.dugmeYazi}>Galeriden Seç</Text>
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, justifyContent: 'center', padding: 24, gap: 16, backgroundColor: '#fff' },
  baslik: { fontSize: 28, fontWeight: '700', textAlign: 'center' },
  alt: { fontSize: 16, textAlign: 'center', color: '#555', marginBottom: 24 },
  durum: { flexDirection: 'row', gap: 8, justifyContent: 'center', alignItems: 'center' },
  hata: { color: '#B00020', textAlign: 'center' },
  dugme: { backgroundColor: '#208AEF', padding: 16, borderRadius: 12, alignItems: 'center' },
  pasif: { opacity: 0.4 },
  dugmeYazi: { color: '#fff', fontSize: 17, fontWeight: '600' },
});
