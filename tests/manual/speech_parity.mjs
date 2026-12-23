// Compares transcribe.cpp with transformers.js:
//   node speech_parity.mjs <transformers.node.mjs> <transcribe> <dir with the model dirs> <model> <dtype> <audio.wav> [options as JSON]
// The options are those of transformers.js: {"return_timestamps": "word", "chunk_length_s": 30}
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [lib, program, dir, model, dtype, file, json = '{}'] = process.argv.slice(2)
const { pipeline, env } = await import(pathToFileURL(resolve(lib)))
env.allowRemoteModels = false
env.localModelPath = resolve(dir)
const options = JSON.parse(json)

const wav = readFileSync(file) // 16-bit mono with the usual header
const samples = Float32Array.from(new Int16Array(wav.buffer, wav.byteOffset + wav.indexOf('data') + 8, (wav.length - wav.indexOf('data') - 8) >> 1), (x) => x / 32768)
const run = await pipeline('automatic-speech-recognition', model, { dtype })
const expected = await run(samples, options)

const args = [resolve(dir, model), file, '--dtype', dtype]
const { return_timestamps, chunk_length_s, stride_length_s, language, task } = options
if (return_timestamps) args.push('--timestamps', return_timestamps === 'word' ? 'word' : 'segment')
if (chunk_length_s) args.push('--chunk', String(chunk_length_s))
if (stride_length_s) args.push('--stride', String(stride_length_s))
if (language) args.push('--language', language)
if (task) args.push('--task', task)
const actual = JSON.parse(execFileSync(program, args, { stdio: ['ignore', 'pipe', 'inherit'] }))

let same = expected.text.trim() === actual.text
if (!same) console.log('transformers.js:', expected.text, '\nhere:', actual.text)
let latest = 0
if (expected.chunks) {
  if (expected.chunks.length !== actual.chunks.length) same = false, console.log(expected.chunks.length, 'chunks, here', actual.chunks.length)
  expected.chunks.forEach((e, i) => {
    const a = actual.chunks[i]
    if (e.text.trim() !== a?.text.trim()) return (same = false), console.log('chunk', i, e, a)
    e.timestamp.forEach((t, k) => t !== null && (latest = Math.max(latest, Math.abs(t - a.timestamp[k]))))
  })
}
console.log(same ? 'same text' : 'DIFFERENT', model, dtype, json, expected.chunks ? `largest difference of a time: ${latest.toFixed(2)} s` : '')
process.exit(same ? 0 : 1)
