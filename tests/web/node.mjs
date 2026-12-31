// The WebGPU tests with onnxruntime-node, which has a provider of that name too: node node.mjs <onnxruntime-node dir> <build dir>...
import { openAsBlob } from 'node:fs'
import { copyFile, mkdtemp, readdir, rm } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { testWebGpu } from './devices.mjs'

const [ortDir, ...builds] = process.argv.slice(2)
if (!ortDir || !builds.length) {
  console.error('usage: node node.mjs <onnxruntime-node dir> <build dir>...')
  process.exit(2)
}
const check = (ok, what) => {
  if (!ok) throw new Error(`check failed: ${what}`)
}
const fails = async (promise, text) => {
  const message = await promise.then(() => 'no error', (e) => e.message)
  check(message.includes(text), `expected '${text}', got '${message}'`)
}
const fixture = (name) => openAsBlob(join(import.meta.dirname, '../fixtures', name))

const ort = createRequire(import.meta.url)(resolve(ortDir))
// The library is one directory, as it is published.
const lib = await mkdtemp(join(tmpdir(), 'tfcpp-node-'))
try {
  await copyFile(join(import.meta.dirname, '../../bindings/web/transformers.mjs'), join(lib, 'transformers.mjs'))
  const found = []
  for (const dir of builds.map((b) => join(b, 'bindings/web'))) {
    for (const name of await readdir(dir)) {
      const build = /^tfcpp\.(\w+)\.(mjs|wasm)$/.exec(name)
      if (!build) continue
      await copyFile(join(dir, name), join(lib, name))
      if (build[2] === 'mjs') found.push(build[1])
    }
  }
  const { AutoCache, createRuntime } = await import(pathToFileURL(join(lib, 'transformers.mjs')))
  for (const build of found) {
    if (build === 'jspi' && !('Suspending' in WebAssembly)) console.log('jspi is skipped: this Node.js does not have it')
    else {
      // The files are made for the Web, and get the .wasm file with fetch(), which does not take files in Node.js.
      const wasm = URL.createObjectURL(await openAsBlob(join(lib, `tfcpp.${build}.wasm`), { type: 'application/wasm' }))
      await testWebGpu({ ort, build, AutoCache, createRuntime: (options) => createRuntime({ ...options, locateFile: () => wasm }), fixture, check, fails, log: console.log })
    }
  }
} finally {
  await rm(lib, { recursive: true, force: true })
}
