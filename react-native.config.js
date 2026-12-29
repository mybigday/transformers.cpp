module.exports = {
  dependency: {
    platforms: {
      android: {
        sourceDir: 'bindings/react-native/android',
        packageImportPath: 'import com.fugood.transformerscpp.TransformersCppPackage;',
        packageInstance: 'new TransformersCppPackage()',
      },
    },
  },
}
