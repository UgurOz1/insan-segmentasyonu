const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// .tflite model dosyası bir varlık (asset) olarak pakete eklenir
config.resolver.assetExts.push('tflite');

module.exports = config;
