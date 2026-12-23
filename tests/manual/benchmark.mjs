// The part of benchmark.py that runs transformers.js:
//   node benchmark.mjs <transformers.node.mjs> <dir with the model dirs> <model> <dtype> <threads> <runs> text <tokens> <prompt>
//   node benchmark.mjs <transformers.node.mjs> <dir with the model dirs> <model> <dtype> <threads> <runs> speech <audio.wav>
// Prints one line for each run, as generate.cpp and transcribe.cpp do.
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [lib, dir, model, dtype, threads, runs, kind, ...rest] = process.argv.slice(2)
const { pipeline, env, BaseStreamer } = await import(pathToFileURL(resolve(lib)))
env.allowRemoteModels = false
env.localModelPath = resolve(dir)
const load = (task) => pipeline(task, model, { dtype, session_options: { intraOpNumThreads: Number(threads) } })

if (kind === 'text') {
  const [tokens, prompt] = rest
  const run = await load('text-generation')
  for (let i = 0; i < runs; ++i) {
    let length, first, count = 0
    class Streamer extends BaseStreamer {
      put(ids) {
        if (length === undefined) return (length = ids[0].length)
        if (count++ === 0) first = performance.now()
      }
      end() {}
    }
    const start = performance.now()
    await run([{ role: 'user', content: prompt }], { max_new_tokens: Number(tokens), min_new_tokens: Number(tokens), do_sample: false, streamer: new Streamer() })
    const end = performance.now()
    console.log(`${length} prompt tokens (0 cached), first token after ${(first - start).toFixed(1)} ms; ${count} tokens, ${(((count - 1) * 1000) / (end - first)).toFixed(1)} per second`)
  }
} else {
  const wav = readFileSync(rest[0]) // 16-bit mono with the usual header
  const at = wav.indexOf('data') + 8
  const samples = Float32Array.from(new Int16Array(wav.buffer.slice(wav.byteOffset + at, wav.byteOffset + wav.length - ((wav.length - at) % 2))), (x) => x / 32768)
  const run = await load('automatic-speech-recognition')
  for (let i = 0; i < runs; ++i) {
    const start = performance.now()
    const { text } = await run(samples)
    const seconds = (performance.now() - start) / 1000
    console.log(`${(samples.length / 16000 / seconds).toFixed(1)} times as fast: ${text.trim()}`)
  }
}
