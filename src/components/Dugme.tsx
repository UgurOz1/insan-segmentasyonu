import { SymbolView, type SymbolViewProps } from 'expo-symbols';
import { Pressable, StyleSheet, Text, type PressableProps } from 'react-native';

import { renk, yaricap } from '@/theme';

type Props = Omit<PressableProps, 'children' | 'style'> & {
  ad: string;
  simge?: SymbolViewProps['name'];
  tur?: 'birincil' | 'ikincil';
  kucuk?: boolean;
};

/** Simgeli, iki türlü (dolu / çerçeveli) düğme. */
export function Dugme({ ad, simge, tur = 'birincil', kucuk = false, disabled, ...rest }: Props) {
  const birincil = tur === 'birincil';
  const yaziRengi = birincil ? '#fff' : renk.yazi;
  return (
    <Pressable
      disabled={disabled}
      style={({ pressed }) => [
        styles.kap,
        kucuk && styles.kucuk,
        birincil ? styles.birincil : styles.ikincil,
        disabled && styles.pasif,
        pressed && styles.basili,
      ]}
      {...rest}>
      {simge && <SymbolView name={simge} size={kucuk ? 16 : 20} tintColor={yaziRengi} />}
      <Text style={[styles.yazi, kucuk && styles.yaziKucuk, { color: yaziRengi }]}>{ad}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  kap: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
    paddingVertical: 17,
    borderRadius: yaricap.orta,
  },
  kucuk: { flex: 1, paddingVertical: 13, borderRadius: yaricap.kucuk, gap: 7 },
  birincil: { backgroundColor: renk.vurgu },
  ikincil: { backgroundColor: renk.yuzey2, borderWidth: 1, borderColor: renk.cizgi },
  pasif: { opacity: 0.4 },
  basili: { opacity: 0.8, transform: [{ scale: 0.985 }] },
  yazi: { fontSize: 17, fontWeight: '700' },
  yaziKucuk: { fontSize: 15 },
});
