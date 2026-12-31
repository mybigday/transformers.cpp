const { existsSync } = require('node:fs')
const { dirname, join } = require('node:path')
const { makeCaches, makeRuntime } = require('../common/native.js')

const ADDON = 'transformers-node.node'

// Next to this file: what `npm run build:node` makes, and what is published, which can be older
const load = () => {
  const found = [join(__dirname, 'build', 'Release', ADDON), join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, ADDON)].find((path) => existsSync(path))
  if (!found) throw new Error(`transformers.cpp has no addon for ${process.platform}-${process.arch}, only for Linux, macOS and Windows on x64 and arm64`)
  return require(found)
}

const LIBRARIES = { linux: 'libonnxruntime.so.1', darwin: 'libonnxruntime.1.dylib', win32: 'onnxruntime.dll' }

// The library of onnxruntime-node, which is loaded only once when the application uses that too
const ortLibrary = () => {
  let root
  try {
    root = dirname(require.resolve('onnxruntime-node/package.json'))
  } catch {
    return '' // the usual name
  }
  const path = join(root, 'bin', 'napi-v6', process.platform, process.arch, LIBRARIES[process.platform] ?? '')
  if (!existsSync(path)) return '' // it has none for macOS on x64
  // Electron unpacks libraries from its archive.
  return path.replace(/app\.asar(?=[\\/])/, 'app.asar.unpacked')
}

// The result comes after the last text, as in the other bindings.
const inOrder = (addon) => ({
  ...addon,
  run(pipeline, inputs, options, data, cache, on_text) {
    if (!on_text) return addon.run(pipeline, inputs, options, data, cache, null)
    let end
    const ended = new Promise((resolve) => {
      end = resolve
    })
    const { promise, stop } = addon.run(pipeline, inputs, options, data, cache, (text, i) => (text === null ? end() : on_text(text, i)))
    return { promise: promise.finally(() => ended), stop }
  },
})

let native
const addon = () => (native ??= inOrder(load()))

const caches = makeCaches(addon)
// One by one, so that Node.js finds the names for import
exports.AutoCache = caches.AutoCache
exports.DynamicCache = caches.DynamicCache
exports.StaticCache = caches.StaticCache

/** @see ../common/index.d.ts */
exports.createRuntime = async ({ runtime = 'ort', library } = {}) => {
  return makeRuntime(addon(), addon().openRuntime(runtime, library ?? (runtime === 'ort' ? ortLibrary() : '')))
}
