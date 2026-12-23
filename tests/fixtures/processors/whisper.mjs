// Writes what transformers.js gives for test_processor.cpp:
//   node whisper.mjs <transformers.node.mjs> > whisper.json
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const { WhisperFeatureExtractor } = await import(pathToFileURL(resolve(process.argv[2])))
const config = {
  feature_extractor_type: 'WhisperFeatureExtractor', processor_class: 'WhisperProcessor',
  feature_size: 80, hop_length: 160, n_fft: 400, n_samples: 480000, nb_max_frames: 3000, sampling_rate: 16000,
}
// The same signal as in test_processor.cpp: a rising tone and noise.
function signal(n) {
  const out = new Float32Array(n)
  let x = 1
  for (let i = 0; i < n; ++i) {
    x = (x * 16807) % 2147483647
    const t = i / 16000
    out[i] = 0.5 * Math.sin(2 * Math.PI * (100 + 300 * t) * t) + 0.05 * (x / 2147483647 - 0.5)
  }
  return out
}
const cases = []
for (const [samples, mels] of [[1000, 80], [16000 * 5, 80], [16000 * 31, 80], [16000 * 3, 128]]) {
  const { input_features } = await new WhisperFeatureExtractor({ ...config, feature_size: mels })(signal(samples))
  cases.push({ samples, mels, dims: input_features.dims, every: 499, values: Array.from(input_features.data).filter((_, i) => i % 499 === 0) })
}
console.log(JSON.stringify({ config, cases }))
