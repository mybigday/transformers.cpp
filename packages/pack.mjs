// Makes the npm packages: node packages/pack.mjs [--partial] [<name>...]
// Puts the files of each into dist/npm/<name>, with the same paths as here, and packs them into dist/npm/<name>-<version>.tgz.
// What has to be built before is an error when it is missing; with --partial it is left out, for tests on one platform.
import { execFileSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

const root = join(import.meta.dirname, '..')
const out = join(root, 'dist/npm')
const shell = process.platform === 'win32' // npm and tsc are scripts there
const json = (path) => JSON.parse(readFileSync(join(root, path), 'utf8'))
const { version, license, author, repository } = json('package.json')

// `sources` are only what git knows, so nothing else that lies around gets published. `built` are paths here, and where they go.
const PACKAGES = {
  'transformers.node': {
    sources: ['bindings/common/native.js', 'bindings/common/index.d.ts', 'bindings/node/index.js'],
    built: Object.fromEntries(
      ['linux', 'darwin', 'win32'].flatMap((os) => [`${os}-x64`, `${os}-arm64`])
        .map((platform) => `bindings/node/prebuilds/${platform}/transformers-node.node`).map((path) => [path, path]),
    ),
  },
  'transformers.rn': {
    // Android compiles the library with the app.
    sources: ['CMakeLists.txt', 'cmake', 'include', 'src', 'third_party', 'tools/serve/media.*', 'tools/serve/api_error.h', 'bindings/c', 'bindings/common', 'bindings/react-native'],
    built: { 'bindings/react-native/ios/TransformersCpp.xcframework': 'bindings/react-native/ios/TransformersCpp.xcframework' },
  },
  'transformers.wasm': {
    sources: [],
    built: Object.fromEntries(
      ['transformers.mjs', ...['jspi', 'asyncify'].flatMap((async) => [`tfcpp.${async}.mjs`, `tfcpp.${async}.wasm`])].map((file) => [`bindings/web/dist/${file}`, file]),
    ),
    // From the comments of transformers.mjs
    finish: (dir) =>
      execFileSync(join(root, 'node_modules/.bin/tsc'), ['--ignoreConfig', '--allowJs', '--declaration', '--emitDeclarationOnly', '--skipLibCheck', '--target', 'esnext', '--module', 'esnext', '--moduleResolution', 'bundler', '--lib', 'esnext,dom,dom.iterable', '--outDir', dir, join(root, 'bindings/web/transformers.mjs')], { stdio: 'inherit', shell }),
  },
}

const args = process.argv.slice(2)
const partial = args.includes('--partial')
const names = args.filter((a) => a !== '--partial')
for (const name of names.length ? names : Object.keys(PACKAGES)) {
  if (!PACKAGES[name]) throw new Error(`no package '${name}': ${Object.keys(PACKAGES).join(', ')}`)
  const { sources, built, finish } = PACKAGES[name]
  const dir = join(out, name)
  rmSync(dir, { recursive: true, force: true })
  const copy = (from, to = from) => {
    mkdirSync(dirname(join(dir, to)), { recursive: true })
    cpSync(join(root, from), join(dir, to), { recursive: true, verbatimSymlinks: true })
  }
  const known = sources.length ? execFileSync('git', ['ls-files', '-z', '--', ...sources], { cwd: root, encoding: 'utf8' }).split('\0').filter(Boolean) : []
  for (const path of [...known, 'LICENSE', 'THIRD_PARTY_NOTICES.txt']) copy(path)

  const missing = Object.keys(built).filter((path) => !existsSync(join(root, path)))
  if (missing.length && !partial) throw new Error(`${name} needs files that are not built:\n  ${missing.join('\n  ')}`)
  for (const [from, to] of Object.entries(built)) if (!missing.includes(from)) copy(from, to)
  finish?.(dir)

  cpSync(join(root, 'packages', name), dir, { recursive: true })
  const { name: published, ...manifest } = json(`packages/${name}/package.json`)
  const page = `https://github.com/mybigday/transformers.cpp`
  const all = { name: published, version, ...manifest, license, author, repository: { ...repository, directory: `packages/${name}` }, homepage: `${page}#readme`, bugs: `${page}/issues` }
  writeFileSync(join(dir, 'package.json'), `${JSON.stringify(all, null, 2)}\n`)
  const [packed] = JSON.parse(execFileSync('npm', ['pack', '--json', '--pack-destination', out, dir], { cwd: out, encoding: 'utf8', shell }))
  const mb = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`
  console.log(`dist/npm/${packed.filename}: ${packed.entryCount} files, ${mb(packed.size)}, unpacked ${mb(packed.unpackedSize)}${missing.length ? `, without ${missing.join(', ')}` : ''}`)
}
