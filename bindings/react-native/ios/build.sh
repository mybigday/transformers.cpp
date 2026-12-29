#!/bin/sh
# Makes TransformersCpp.xcframework: the C interface and everything below it as one static library per platform. Needs Xcode and CMake.
# It cannot be libtransformers-cpp.a: that is what CocoaPods makes of the pod.
set -e
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
out=$PWD/TransformersCpp.xcframework
work=$PWD/build
rm -rf "$out" "$work/headers"
mkdir -p "$work/headers"
cp "$root/bindings/c/tfcpp.h" "$work/headers/"
libraries=
build() { # name, system, sdk, architectures, first version
    cmake -S "$root" -B "$work/$1" -G Xcode -DCMAKE_SYSTEM_NAME="$2" -DCMAKE_OSX_SYSROOT="$3" -DCMAKE_OSX_ARCHITECTURES="$4" -DCMAKE_OSX_DEPLOYMENT_TARGET="$5" \
        -DTFCPP_BUILD_TOOLS=OFF -DTFCPP_BUILD_TESTS=OFF -DTFCPP_GRAMMAR=OFF -DTFCPP_PINYIN=OFF -DTFCPP_PHONEMIS=OFF -DTFCPP_BINDING_C=ON -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO
    cmake --build "$work/$1" --config Release --target tfcpp-c
    # Below *.build are the parts that Xcode made the libraries of, one for each architecture.
    find "$work/$1" -name '*.a' -path '*Release*' ! -path '*.build/*' -print0 | xargs -0 libtool -static -o "$work/$1/libtfcpp-all.a"
    libraries="$libraries -library $work/$1/libtfcpp-all.a -headers $work/headers"
}
build ios iOS iphoneos arm64 15.1
build ios-simulator iOS iphonesimulator "arm64;x86_64" 15.1
build tvos tvOS appletvos arm64 15.1
build tvos-simulator tvOS appletvsimulator "arm64;x86_64" 15.1
# shellcheck disable=SC2086
xcodebuild -create-xcframework $libraries -output "$out"
