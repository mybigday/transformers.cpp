require 'json'

package = JSON.parse(File.read(File.join(__dir__, 'package.json')))

Pod::Spec.new do |s|
  s.name = 'transformers-cpp'
  s.version = package['version']
  s.summary = package['description']
  s.homepage = 'https://github.com/mybigday/transformers.cpp'
  s.license = package['license']
  s.author = package['author']
  s.platforms = { ios: '15.1', tvos: '15.1' }
  s.source = { git: 'https://github.com/mybigday/transformers.cpp.git', tag: "v#{s.version}" }
  s.source_files = 'bindings/react-native/ios/*.mm', 'bindings/react-native/cpp/*.{h,cpp}'
  s.vendored_frameworks = 'bindings/react-native/ios/TransformersCpp.xcframework' # by ios/build.sh
  s.pod_target_xcconfig = { 'CLANG_CXX_LANGUAGE_STANDARD' => 'c++20' }
  s.dependency 'onnxruntime-c', '>= 1.31.0'
  # ONNX Runtime needs these, but its pod does not name them.
  s.libraries = 'z', 'sqlite3'
  s.frameworks = 'Network'
  install_modules_dependencies(s)
end
