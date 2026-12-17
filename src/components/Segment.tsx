import { Pressable, StyleSheet, Text, View } from 'react-native';

import { renk, yaricap } from '@/theme';

type Props<T extends string> = {
  secenekler: { id: T; ad: string }[];
  secili: T;
  onSec: (id: T) => void;
};

/** Koyu zeminde seçili öğesi vurgulanan sekme grubu. */
export function Segment<T extends string>({ secenekler, secili, onSec }: Props<T>) {
  return (
    <View style={styles.kap}>
      {secenekler.map((m) => {
        const aktif = secili === m.id;
        return (
          <Pressable key={m.id} onPress={() => onSec(m.id)} style={[styles.oge, aktif && styles.aktif]}>
            <Text style={[styles.yazi, aktif && styles.aktifYazi]} numberOfLines={1}>
              {m.ad}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  kap: {
    flexDirection: 'row',
    backgroundColor: renk.zemin,
    borderRadius: yaricap.kucuk,
    padding: 4,
    borderWidth: 1,
    borderColor: renk.cizgi,
  },
  oge: { flex: 1, paddingVertical: 9, borderRadius: 9, alignItems: 'center' },
  aktif: { backgroundColor: renk.vurgu },
  yazi: { color: renk.soluk, fontSize: 13, fontWeight: '600' },
  aktifYazi: { color: '#fff' },
});
