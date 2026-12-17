import { Canvas, Circle, RadialGradient, vec } from '@shopify/react-native-skia';
import { StyleSheet, useWindowDimensions } from 'react-native';

/** Koyu zemin üzerinde iki yumuşak renk ışığı (mavi ve mor). */
export function Zemin() {
  const { width, height } = useWindowDimensions();
  return (
    <Canvas style={StyleSheet.absoluteFill} pointerEvents="none">
      <Circle cx={width * 0.1} cy={height * 0.08} r={width * 0.9}>
        <RadialGradient
          c={vec(width * 0.1, height * 0.08)}
          r={width * 0.9}
          colors={['rgba(76,141,255,0.30)', 'rgba(76,141,255,0)']}
        />
      </Circle>
      <Circle cx={width * 0.95} cy={height * 0.85} r={width * 0.9}>
        <RadialGradient
          c={vec(width * 0.95, height * 0.85)}
          r={width * 0.9}
          colors={['rgba(123,92,255,0.28)', 'rgba(123,92,255,0)']}
        />
      </Circle>
    </Canvas>
  );
}
