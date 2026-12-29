#!/bin/sh
# Makes dist/, the files of the npm package for the Web. Needs Emscripten and CMake.
set -e
cd "$(dirname "$0")"
root=$(cd ../.. && pwd)
rm -rf dist
mkdir dist
for async in jspi asyncify; do
    emcmake cmake -S "$root" -B "build/$async" -DTFCPP_WEB_ASYNC=$async
    cmake --build "build/$async" --parallel "${JOBS:-4}"
    cp "build/$async/bindings/web/tfcpp.$async.mjs" "build/$async/bindings/web/tfcpp.$async.wasm" dist/
done
cp transformers.mjs dist/
