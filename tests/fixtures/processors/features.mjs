// Writes what transformers.js gives for test_processor.cpp:
//   node features.mjs <packages/transformers of transformers.js> > features.json
import { registerHooks } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

// The sources import some packages that only run elsewhere.
registerHooks({
  resolve: (name, context, next) => (/^react-native|^onnxruntime-react-native|-native$/.test(name) ? { url: 'data:text/javascript,export default {}', shortCircuit: true } : next(name, context)),
})
const load = (file) => import(pathToFileURL(resolve(process.argv[2], file)))
const lib = { ...(await load('src/transformers.js')), ...(await load('src/utils/audio.js')) }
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

// The Kaldi filter banks have no class of their own there, so this one is made of its functions.
class Kaldi {
  constructor(config) { this.config = config }
  async banks(audio) {
    const c = this.config
    const filters = lib.mel_filter_bank(257, c.num_mel_bins, c.low_freq ?? 20, 8000 + (c.high_freq ?? 0), 16000, null, 'kaldi', true)
    const window = lib.window_function(400, c.window_type ?? 'povey', { periodic: false })
    let signal = audio
    if (c.snip_edges === false) {
      const n = audio.length, frames = Math.floor((n + 80) / 160)
      signal = Float32Array.from({ length: (frames - 1) * 160 + 400 }, (_, i) => {
        let at = i - 120
        while (at < 0 || at >= n) at = at < 0 ? -1 - at : 2 * n - 1 - at
        return audio[at]
      })
    }
    return lib.spectrogram(signal.map((x) => x * (c.waveform_scale ?? 1)), window, 400, 160, {
      fft_length: 512, power: 2, center: false, preemphasis: 0.97, mel_filters: filters, log_mel: 'log', mel_floor: 1.192092955078125e-7, remove_dc_offset: true, transpose: true,
    })
  }
  async _call(audio) {
    const banks = await this.banks(audio)
    return { input_features: banks.unsqueeze(0), attention_mask: { data: Array(banks.dims[0]).fill(1n) } }
  }
}
class SenseVoice extends Kaldi {
  async _call(audio) {
    const { lfr_m, lfr_n, cmvn_shift, cmvn_scale } = this.config
    const { data, dims: [n, mels] } = await this.banks(audio)
    const frames = Math.ceil(n / lfr_n), out = []
    for (let t = 0; t < frames; ++t) {
      for (let i = 0; i < lfr_m; ++i) {
        const at = Math.min(Math.max(t * lfr_n + i - (lfr_m - 1) / 2, 0), n - 1)
        for (let m = 0; m < mels; ++m) out.push((data[at * mels + m] + cmvn_shift[i * mels + m]) * cmvn_scale[i * mels + m])
      }
    }
    return { input_features: { dims: [1, frames, lfr_m * mels], data: out }, attention_mask: { data: Array(frames).fill(1n) } }
  }
}

const numbers = (n, f) => Array.from({ length: n }, (_, i) => f(i))
const configs = [
  [lib.ParakeetFeatureExtractor, { feature_extractor_type: 'ParakeetFeatureExtractor', feature_size: 80, hop_length: 160, n_fft: 512, preemphasis: 0.97, win_length: 400 }],
  [lib.ParakeetFeatureExtractor, { feature_extractor_type: 'ParakeetFeatureExtractor', feature_size: 128, hop_length: 160, n_fft: 512, preemphasis: 0.97, win_length: 400 }],
  [lib.SeamlessM4TFeatureExtractor, { feature_extractor_type: 'SeamlessM4TFeatureExtractor', num_mel_bins: 80, feature_size: 80, stride: 2, padding_value: 1 }],
  [Kaldi, { feature_extractor_type: 'ZipformerFeatureExtractor', num_mel_bins: 80, high_freq: -400, snip_edges: false }],
  [SenseVoice, { feature_extractor_type: 'SenseVoiceFeatureExtractor', num_mel_bins: 80, window_type: 'hamming', waveform_scale: 32768, lfr_m: 7, lfr_n: 6,
    cmvn_shift: numbers(560, (i) => -8 - i / 560), cmvn_scale: numbers(560, (i) => 0.2 + i / 5600) }],
  [lib.Wav2Vec2FeatureExtractor, { feature_extractor_type: 'Wav2Vec2FeatureExtractor', do_normalize: true }],
]
const cases = []
for (const [type, settings] of configs) {
  for (const samples of [1000, 16000 * 5 + 77, 16000 * 5 + 240]) {
    const config = { ...settings, sampling_rate: 16000 }
    const out = await new type({ ...config })._call(signal(samples))
    const [name] = Object.keys(out)
    const { dims, data } = out[name]
    // transformers.js masks nothing at all when it adds a frame for the stride; transformers masks that one.
    let mask = Number(Array.from(out.attention_mask.data).reduce((a, b) => a + b, 0n))
    if (config.stride && mask === 0) mask = dims[1] - 1
    const every = 1 + Math.floor(data.length / 400)
    cases.push({ config, samples, name, dims, mask, every, values: Array.from(data).filter((_, i) => i % every === 0).map((x) => +x.toPrecision(8)) })
  }
}
console.log(JSON.stringify({ cases }))
