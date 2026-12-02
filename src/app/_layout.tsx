import { Stack } from 'expo-router';

import { ModelProvider } from '@/model/ModelProvider';

export default function RootLayout() {
  return (
    <ModelProvider>
      <Stack screenOptions={{ headerShown: false }} />
    </ModelProvider>
  );
}
