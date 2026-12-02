import { createContext, useContext, type ReactNode } from 'react';
import { useTensorflowModel, type TensorflowPlugin } from 'react-native-fast-tflite';

const ModelContext = createContext<TensorflowPlugin | null>(null);

/** Modeli uygulama açılırken bir kez yükler; ekranlar `useSegModel` ile durumu okur. */
export function ModelProvider({ children }: { children: ReactNode }) {
  // eslint-disable-next-line @typescript-eslint/no-require-imports -- Metro varlık yüklemesi require ister
  const plugin = useTensorflowModel(require('../../assets/model/person_seg.tflite'), []);
  return <ModelContext.Provider value={plugin}>{children}</ModelContext.Provider>;
}

export function useSegModel(): TensorflowPlugin {
  const deger = useContext(ModelContext);
  if (!deger) {
    throw new Error('useSegModel, ModelProvider içinde kullanılmalı');
  }
  return deger;
}
