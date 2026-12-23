// Writes what transformers.js gives for real models, for pipeline_parity.cpp:
//   node pipeline_parity.mjs <transformers.node.mjs> <task> <model dir> <dtype> > golden.json
import { basename, dirname, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [lib, task, model, dtype] = process.argv.slice(2)
const { pipeline, env } = await import(pathToFileURL(resolve(lib)))
env.allowRemoteModels = false
env.localModelPath = dirname(resolve(model))
const run = await pipeline(task, basename(model), { dtype, device: 'cpu' })
// None is long enough to be truncated: transformers.js then drops the final [SEP], unlike Hugging
// Face `tokenizers`, which test_tokenizer compares with.
const texts = ['I love this movie!', 'The plot was dull, and the acting even worse...', 'naïve café 今天天氣很好', 'ok ' + 'word '.repeat(500)]
const cases = []
if (task === 'text-generation') {
  texts[3] = 'Count from one to twenty. '.repeat(40)
  for (const options of [{}, { repetition_penalty: 1.2 }, { no_repeat_ngram_size: 3 }]) {
    for (const text of texts) {
      const ids = []
      const streamer = { put: (x) => ids.push(x[0].map(Number)), end() {} } // the prompt comes first
      await run([{ role: 'user', content: text }], { max_new_tokens: 60, do_sample: false, ...options, streamer })
      cases.push({ text, options, prompt_tokens: ids[0].length, output: ids.slice(1).flat() })
    }
  }
  texts.length = 0
}
for (const text of texts) {
  if (task === 'text-classification') {
    cases.push({ text, output: (await run([text], { top_k: null }))[0] })
  } else {
    cases.push({ text, output: Array.from((await run(text, { pooling: 'mean', normalize: true })).data) })
  }
}
console.log(JSON.stringify({ task, model: resolve(model), dtype, cases }))
