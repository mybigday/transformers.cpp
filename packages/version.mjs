// Run by `npm version`: writes the version of package.json to the other places that have one.
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const root = join(import.meta.dirname, '..')
const { version } = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'))
const PLACES = [
  ['CMakeLists.txt', /(?<=project\(transformers\.cpp VERSION )[\d.]+/, version.split('-')[0]], // CMake has only numbers
  ['pyproject.toml', /(?<=\nversion = ")[^"]+/, version],
]
for (const [path, place, value] of PLACES) {
  const text = readFileSync(join(root, path), 'utf8')
  if (!place.test(text)) throw new Error(`no version in ${path}`)
  writeFileSync(join(root, path), text.replace(place, value))
}
execFileSync('git', ['add', ...PLACES.map(([path]) => path)], { cwd: root })
