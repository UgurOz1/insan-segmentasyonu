import { ScrollView, StyleSheet, Text } from 'react-native';

import { useSegModel } from '@/model/ModelProvider';

// Geçici kontrol ekranı (Görev 3): model yüklendi mi, giriş/çıkış şekilleri doğru mu?
export default function Index() {
  const plugin = useSegModel();
  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.baslik}>Model durumu: {plugin.state}</Text>
      {plugin.state === 'loaded' && (
        <>
          <Text style={styles.satir}>Girdi: {JSON.stringify(plugin.model.inputs)}</Text>
          <Text style={styles.satir}>Çıktı: {JSON.stringify(plugin.model.outputs)}</Text>
          <Text style={styles.satir}>Delegeler: {JSON.stringify(plugin.model.delegates)}</Text>
        </>
      )}
      {plugin.state === 'error' && <Text style={styles.hata}>{String(plugin.error)}</Text>}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flexGrow: 1, justifyContent: 'center', padding: 24, gap: 12 },
  baslik: { fontSize: 20, fontWeight: '600' },
  satir: { fontSize: 14 },
  hata: { fontSize: 14, color: '#B00020' },
});
