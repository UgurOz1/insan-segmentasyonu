import {
  Blur,
  Canvas,
  Circle,
  Group,
  LinearGradient,
  Path,
  Rect,
  RoundedRect,
  vec,
} from '@shopify/react-native-skia';
import { useEffect } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { Easing, useDerivedValue, useSharedValue, withRepeat, withTiming } from 'react-native-reanimated';

/** Çizimin tasarlandığı sabit alan; ekrana ölçeklenir. */
const SAHNE_W = 300;
const SAHNE_H = 240;

function Arkaplan() {
  return (
    <Group>
      <Rect x={0} y={0} width={SAHNE_W} height={SAHNE_H}>
        <LinearGradient start={vec(0, 0)} end={vec(0, SAHNE_H)} colors={['#7EC8FF', '#FFE3B8']} />
      </Rect>
      <Circle cx={240} cy={50} r={26} color="#FFD166" />
      <Path path="M0 170 Q70 105 150 160 T300 140 L300 240 L0 240 Z" color="#4CB782" />
      <Path path="M0 200 Q90 160 180 195 T300 185 L300 240 L0 240 Z" color="#2F9E6B" />
      {[28, 70, 262].map((x, i) => (
        <Group key={x}>
          <Rect x={x - 3} y={150 + i * 6} width={6} height={26} color="#7A4B2A" />
          <Circle cx={x} cy={140 + i * 6} r={20} color="#1F7A4D" />
        </Group>
      ))}
      <Circle cx={60} cy={110} r={4} color="#FFFFFF" />
      <Circle cx={120} cy={70} r={3} color="#FFFFFF" />
      <Circle cx={200} cy={100} r={3} color="#FFFFFF" />
    </Group>
  );
}

function Kisi() {
  return (
    <Group>
      <RoundedRect x={128} y={112} width={44} height={86} r={18} color="#208AEF" />
      <RoundedRect x={112} y={120} width={16} height={60} r={8} color="#208AEF" />
      <RoundedRect x={172} y={120} width={16} height={60} r={8} color="#208AEF" />
      <RoundedRect x={132} y={190} width={15} height={40} r={7} color="#1B3A5F" />
      <RoundedRect x={153} y={190} width={15} height={40} r={7} color="#1B3A5F" />
      <Circle cx={150} cy={92} r={20} color="#F2C29B" />
      <Path path="M129 90 Q150 62 171 90 Q150 76 129 90 Z" color="#3B2A20" />
    </Group>
  );
}

/** Ana ekran vitrini: kaydıran çizgiyle solda orijinal, sağda arka planı bulanık görüntü. */
export function HeroDemo({ width }: { width: number }) {
  const height = Math.round((width * SAHNE_H) / SAHNE_W);
  const olcek = width / SAHNE_W;
  const konum = useSharedValue(0.5);

  useEffect(() => {
    konum.value = withRepeat(withTiming(1, { duration: 3200, easing: Easing.inOut(Easing.quad) }), -1, true);
  }, [konum]);

  const cizgiX = useDerivedValue(() => 12 + konum.value * (width - 24));
  const sagKirp = useDerivedValue(() => ({
    x: cizgiX.value,
    y: 0,
    width: width - cizgiX.value,
    height,
  }));
  const cizgiSol = useDerivedValue(() => cizgiX.value - 1.5);

  return (
    <View style={[styles.kap, { width, height }]}>
      <Canvas style={{ width, height }}>
        <Group transform={[{ scale: olcek }]}>
          <Arkaplan />
          <Kisi />
        </Group>
        <Group clip={sagKirp}>
          <Group transform={[{ scale: olcek }]}>
            <Group layer>
              <Arkaplan />
              <Blur blur={7} />
            </Group>
            <Kisi />
          </Group>
        </Group>
        <Rect x={cizgiSol} y={0} width={3} height={height} color="#FFFFFF" />
        <Circle cx={cizgiX} cy={height / 2} r={15} color="#FFFFFF" />
        <Circle cx={cizgiX} cy={height / 2} r={6} color="#208AEF" />
      </Canvas>
      <Text style={[styles.etiket, styles.sol]}>Orijinal</Text>
      <Text style={[styles.etiket, styles.sag]}>Bulanık</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  kap: { borderRadius: 20, overflow: 'hidden', alignSelf: 'center' },
  etiket: {
    position: 'absolute',
    top: 10,
    color: '#fff',
    fontSize: 12,
    fontWeight: '700',
    backgroundColor: 'rgba(0,0,0,0.35)',
    paddingVertical: 3,
    paddingHorizontal: 9,
    borderRadius: 10,
    overflow: 'hidden',
  },
  sol: { left: 10 },
  sag: { right: 10 },
});
