// Runs page.mjs in headless Chrome: node run.mjs <onnxruntime-web dist> <build dir>... [--model file.gtuf graph.onnx]
// The tests of LiteRT run when @litertjs/core is installed next to onnxruntime-web.
// A build dir is one of TFCPP_WEB_ASYNC (it holds bindings/web/tfcpp.*.mjs). CHROME names the browser.
import { spawn } from 'node:child_process'
import { createReadStream } from 'node:fs'
import { access, mkdtemp, rm, stat } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { basename, dirname, extname, join, normalize, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const argv = process.argv.slice(2)
const at = argv.indexOf('--model')
const [model, graph] = at < 0 ? [] : argv.splice(at, 3).slice(1)
const [ortDist, ...builds] = argv
if (!ortDist || !builds.length) {
  console.error('usage: node run.mjs <onnxruntime-web dist> <build dir>... [--model file.gtuf graph.onnx]')
  process.exit(2)
}

const TYPES = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm' }
const ROOTS = {
  test: [here],
  lib: [join(here, '../../bindings/web'), ...builds.map((b) => join(b, 'bindings/web'))],
  ort: [ortDist],
  npm: [resolve(ortDist, '../..')],
  fixtures: [join(here, '../fixtures'), process.env.GTUF_DIR].filter(Boolean),
  model: model ? [dirname(resolve(model))] : [],
}
let served = 0
let finish
const result = new Promise((r) => (finish = r))

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x')
  if (req.method === 'POST') {
    let body = ''
    for await (const chunk of req) body += chunk
    res.end()
    if (url.pathname === '/log') console.log(body)
    else finish(body)
    return
  }
  if (url.pathname === '/served') return res.end(String(served))
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
  res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
  const [, root, ...rest] = decodeURIComponent(url.pathname).split('/')
  for (const dir of ROOTS[root] ?? []) {
    const path = join(dir, normalize('/' + rest.join('/')))
    const info = await stat(path).catch(() => null)
    if (!info?.isFile()) continue
    res.setHeader('Content-Type', TYPES[extname(path)] ?? 'application/octet-stream')
    const range = /^bytes=(\d+)-(\d+)$/.exec(url.searchParams.has('norange') ? '' : (req.headers.range ?? ''))
    if (!range) return createReadStream(path).pipe(res)
    const start = Number(range[1])
    const end = Math.min(Number(range[2]), info.size - 1)
    res.writeHead(206, { 'Content-Range': `bytes ${start}-${end}/${info.size}`, 'Content-Length': end - start + 1 })
    served += end - start + 1
    return createReadStream(path, { start, end }).pipe(res)
  }
  res.writeHead(404).end()
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))

const profile = await mkdtemp(join(tmpdir(), 'tfcpp-chrome-'))
const query = new URLSearchParams(model ? { model: basename(model), graph } : {})
if (await access(resolve(ortDist, '../../@litertjs/core')).then(() => true, () => false)) query.set('litert', '')
const chrome = spawn(
  process.env.CHROME ?? 'google-chrome',
  ['--headless=new', `--user-data-dir=${profile}`, '--no-first-run', '--disable-extensions',
   '--enable-features=WebMachineLearningNeuralNetwork', '--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader', // as on computers without a GPU
   ...(process.env.CHROME_FLAGS?.split(' ') ?? []), `http://127.0.0.1:${server.address().port}/test/index.html?${query}`],
  { stdio: 'ignore' },
)
chrome.on('error', (e) => finish(`cannot start the browser: ${e.message}`))
const timer = setTimeout(() => finish('timeout'), 90_000)
const verdict = await result
clearTimeout(timer)
console.log(verdict)
if (chrome.exitCode === null && chrome.pid) {
  chrome.kill()
  await new Promise((r) => chrome.once('exit', r))
}
server.closeAllConnections()
server.close()
await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
process.exitCode = verdict === 'ok' ? 0 : 1
