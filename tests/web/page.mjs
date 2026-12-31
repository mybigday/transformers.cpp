import { AutoCache, DynamicCache, StaticCache, createRuntime } from '/lib/transformers.mjs'
import { testWebGpu, testWebNn } from './devices.mjs'

const log = (body) => fetch('/log', { method: 'POST', body })
const served = async () => Number(await (await fetch('/served')).text())
const check = (ok, what) => {
  if (!ok) throw new Error(`check failed: ${what}`)
}
const fails = async (promise, text) => {
  const message = await promise.then(() => 'no error', (e) => e.message)
  check(message.includes(text), `expected '${text}', got '${message}'`)
}
const fixture = async (name) => (await fetch(`/fixtures/${name}`)).blob()

async function testBuild(ort, build) {
  const rt = await createRuntime({ ort, build })
  const ids = (...values) => new ort.Tensor('int64', BigInt64Array.from(values, BigInt), [values.length])
  const row = (y, i, first) => check(y.data[32 * i] === first && y.data[32 * i + 31] === first + 31, `row ${first}`)

  const names = ['inline.onnx', 'typed.onnx', 'external.onnx', 'external.onnx_data', 'subgraph.onnx', 'subgraph.onnx_data']
  const files = Object.fromEntries(await Promise.all(names.map(async (n) => [n, await fixture(n)])))
  const sources = { files, blob: await fixture('fixtures.gtuf'), url: '/fixtures/fixtures.gtuf' }

  for (const [kind, source] of Object.entries(sources)) {
    const model = await rt.open(source)
    check(names.every((n) => model.files.some((f) => f.name === n)), `${kind}: files`)
    for (const graph of names.filter((n) => n.endsWith('.onnx'))) {
      const session = await model.load(graph)
      check(session.inputs[0].name === 'ids' && session.inputs[0].type === 'int64', 'inputs')
      const { y } = await session.run({ ids: ids(0, 63, 7) })
      row(y, 0, 0)
      row(y, 1, 6300)
      row(y, 2, 700)
      // Several at once: C++ handles one at a time.
      const many = await Promise.all([1, 2, 3, 4].map((i) => session.run({ ids: ids(i) })))
      many.forEach((r, i) => row(r.y, 0, 100 * (i + 1)))
      await session.release()
    }
    if (kind !== 'files') check((await model.json('config.json')).model_type === 'fixture', 'json')
    await fails(model.load('nope.onnx'), "no file 'nope.onnx'")
    await fails(model.load('external.onnx_data'), '')
    const session = await model.load('inline.onnx')
    await fails(session.run({}), 'inference failed')
    row((await session.run({ ids: ids(5) })).y, 0, 500) // still works after an error
    await session.release()
    await model.close()
    check(rt.heldObjects === 0, `${kind}: ${rt.heldObjects} objects are leaked`)
  }
  await fails(rt.open(new Blob(['x'.repeat(100)])), 'bad magic')
  await fails(rt.open('/fixtures/fixtures.gtuf?norange'), 'range requests')
  await fails(rt.open('/fixtures/nope.gtuf'), 'HTTP 404')
  await fails(rt.open({ '../x': new Blob([]) }), 'invalid file name')
  check(rt.heldObjects === 0, 'objects are leaked by errors')
  await log(`${build}: ok`)
}

const near = (a, b) => Math.abs(a - b) < 1e-4
const text = async (path) => (await fixture(path)).text()

// Pipelines with .onnx files
async function testOnnxPipelines(ort, build) {
  const rt = await createRuntime({ ort, build })
  const vocab = Object.fromEntries(Array.from({ length: 32 }, (_, i) => [`w${i}`, i]))
  const json = (value) => new Blob([JSON.stringify(value)])
  const model = await rt.open({
    'config.json': json({ model_type: 'gpt2', architectures: ['GPT2LMHeadModel'], max_position_embeddings: 32 }),
    'tokenizer.json': json({ added_tokens: [], pre_tokenizer: { type: 'WhitespaceSplit' }, model: { type: 'WordLevel', unk_token: 'w0', vocab } }),
    'onnx/model.onnx': await fixture('generation/growing.onnx'),
  })
  const generate = await model.pipeline('text-generation')
  const options = { max_new_tokens: 8 }
  const { ids, finish_reason } = await generate('w1 w2 w3', options)
  check(ids.length === 8 && finish_reason === 'length', `ids ${ids}`)
  check(`${ids}` === '27,29,24,13,18,19,20,12', `ids ${ids}`) // as natively
  let streamed = ''
  const cache = new AutoCache()
  const again = await generate('w1 w2 w3', { ...options, cache, on_text: (part) => void (streamed += part) })
  check(streamed === again.text && `${again.ids}` === `${ids}`, `streamed '${streamed}', not '${again.text}'`)
  const stopped = await generate('w1 w2 w3', { ...options, on_text: () => false })
  check(stopped.ids.length < 8, 'on_text cannot stop')
  await fails(generate('w1 w2 w3', { ...options, on_text: () => { throw new Error('of the page') } }), 'of the page')
  check(`${(await generate(['w1 w2 w3', 'w1 w2 w3'], options)).map((r) => r.ids)}` === `${[...ids, ...ids]}`, 'a batch')
  check(cache.implementation === 'dynamic' && cache.length > 3, `${cache.implementation} ${cache.length}`)
  const saved = await cache.save()
  await cache.clear()
  await fails(cache.save(), 'is empty')
  const expected = `${(await generate('w1 w2 w3 w4', options)).ids}`
  for (const type of [AutoCache, DynamicCache]) {
    const loaded = await type.load(saved)
    check(saved instanceof Uint8Array && loaded instanceof type && loaded.length > 3, `${loaded.length} tokens in a file`)
    await fails(loaded.save(), 'nothing new to save')
    const later = generate('w1 w2 w3 w4', { ...options, cache: loaded })
    await loaded.release() // after the call
    check(`${(await later).ids}` === expected, 'ids with a cache for later')
  }
  const unused = await AutoCache.load(saved)
  await generate('w1 w2 w3 w4', { ...options, cache: unused })
  check(unused.reused === 3, `${unused.reused} tokens of a cache for later`)
  await unused.release()
  await cache.release()
  await fails(generate('w1', { cache }), 'released')
  await fails(generate('w1', { cache: {} }), 'must be an AutoCache')
  await fails(AutoCache.load(new Uint8Array(20)), 'cannot load the cache')
  const small = new StaticCache({ max_cache_len: 8 })
  await fails(generate('w1', { cache: small }), 'needs a DynamicCache')
  await small.release()
  await fails(model.pipeline('no-task'), "unknown task 'no-task'")
  await fails(rt.open({ 'model.tflite': new Blob(['x']), 'config.json': json({}) }).then((m) => m.load('model.tflite').finally(() => m.close())), 'needs LiteRT.js')
  await generate.release()
  await model.close()
  check(rt.heldObjects === 0, `${rt.heldObjects} objects are leaked`)
  await log(`${build}: pipelines ok`)
}

// Pipelines with .tflite files: tests/fixtures/tflite/generate.py
async function testLiteRt(litert, build) {
  const rt = await createRuntime({ litert, build })
  const expected = JSON.parse(await text('tflite/expected.json'))
  const open = (dir, ...names) => rt.open(Object.fromEntries(['config.json', 'model.tflite', ...names].map((n) => [n, `/fixtures/tflite/${dir}/${n}`])))
  const same = (labels, names, scores) => {
    check(labels.length === names.length, 'labels')
    for (const { label, score } of labels) check(near(score, scores[names.indexOf(label)]), `${label}: ${score}`)
  }

  const texts = Object.keys(expected.text)
  for (const source of [await fixture('text.gtuf'), '/fixtures/text.gtuf']) {
    const packed = await rt.open(source)
    const run = await packed.pipeline('text-classification')
    same(await run(texts[0], { top_k: 3 }), ['bad', 'fair', 'good'], expected.text[texts[0]])
    await run.release()
    await packed.close()
  }

  const words = await open('text', 'tokenizer.json', 'tokenizer_config.json')
  const classify = await words.pipeline('text-classification')
  const labels = await classify(texts, { top_k: 3 })
  texts.forEach((t, i) => same(labels[i], ['bad', 'fair', 'good'], expected.text[t]))
  same(await classify(texts[0], { top_k: 3 }), ['bad', 'fair', 'good'], expected.text[texts[0]])
  await fails(classify('one', { top_k: 'x' }), 'type must be number')
  await classify.release()
  const session = await words.load('model.tflite')
  const tensor = (values) => ({ type: 'int32', dims: [1, 8], data: Int32Array.from(values) })
  const feeds = Object.fromEntries(session.inputs.map(({ name }) => [name, tensor([1, 1, 1, 0, 0, 0, 0, 0])]))
  const [out] = Object.values(await session.run(feeds))
  check(out.type === 'float32' && `${out.dims}` === '1,3', 'session')
  await fails(session.run({}), 'needs the input')
  await fails(session.run(Object.fromEntries(session.inputs.map(({ name }) => [name, { ...tensor([1]), dims: [1, 1] }]))), 'the graph takes')
  await session.release()
  await words.close()

  const pictures = await open('image', 'preprocessor_config.json')
  const see = await pictures.pipeline('image-classification')
  const [r, g, b] = expected.image.color
  const image = new ImageData(Uint8ClampedArray.from({ length: 9 * 7 * 4 }, (_, i) => [r, g, b, 255][i % 4]), 9, 7)
  same(await see(image, { top_k: 3 }), ['red', 'green', 'blue'], expected.image.scores)
  await fails(see([{ data: new Uint8Array(5), width: 2, height: 2 }, image]), 'does not fit')
  await see.release()
  await pictures.close()

  const decoder = await open('decoder', 'tokenizer.json')
  const generate = await decoder.pipeline('text-generation')
  for (const [prompt, rest] of Object.entries(expected.decoder)) check((await generate(prompt)).text.includes(rest), 'text')
  await generate.release()
  await decoder.close()

  // Outputs that are tensors
  const encoder = await rt.open({ 'config.json': new Blob(['{"model_type":"bert","architectures":["BertModel"]}']), 'model.tflite': '/fixtures/tflite/decoder/model.tflite', 'tokenizer.json': '/fixtures/tflite/decoder/tokenizer.json' })
  const extract = await encoder.pipeline('feature-extraction')
  const states = await extract('one two')
  check(states.type === 'float32' && states.dims.at(-1) === 9 && states.data.length === states.dims.reduce((a, d) => a * d), `states ${states.dims}`)
  check(states.data[2] === 4 && states.data[9 + 3] === 4, 'states')
  await extract.release()
  await encoder.close()

  const flex = await open('flex', 'tokenizer.json')
  await fails(flex.pipeline('text-classification').then((run) => run('one').finally(() => run.release())), 'the operator Erf of TensorFlow')
  await flex.close()
  check(rt.heldObjects === 0, `${rt.heldObjects} objects are leaked`)
  await log(`${build}: LiteRT ok`)
}

// Compares a real model with onnxruntime-web alone.
async function testModel(ort, file, graph) {
  const rt = await createRuntime({ ort })
  const before = await served()
  const model = await rt.open(`/model/${file}`)
  await log(`open: ${(await served()) - before} bytes downloaded`)
  let start = performance.now()
  const session = await model.load(graph)
  await log(`load: ${Math.round(performance.now() - start)} ms, ${((await served()) - before) / 1e6} MB downloaded`)

  const feeds = {}
  await log(session.inputs.map((i) => `${i.name}:${i.type}[${i.shape}]`).slice(0, 4).join(' '))
  for (const { name, type, shape } of session.inputs) {
    if (name.startsWith('past_key_values')) {
      feeds[name] = new ort.Tensor(type, new Float32Array(0), [1, shape[1], 0, shape[3]])
    } else if (type === 'bool') {
      feeds[name] = new ort.Tensor('bool', [false], [1])
    } else if (type === 'float32') { // encoder_hidden_states
      feeds[name] = new ort.Tensor(type, Float32Array.from({ length: 1500 * shape[2] }, (_, i) => (i % 200) / 100 - 1), [1, 1500, shape[2]])
    } else {
      const value = (_, i) => BigInt(/mask/.test(name) ? 1 : /position/.test(name) ? i : /type/.test(name) ? 0 : 100 + 37 * i)
      feeds[name] = new ort.Tensor('int64', BigInt64Array.from({ length: 8 }, value), [1, 8])
    }
  }
  const ours = await session.run(feeds)
  const entry = new Uint8Array(await (await fetch(`/model/${graph.split('/').pop()}`)).arrayBuffer())
  if (entry.length > 1000) {
    const plain = await ort.InferenceSession.create(entry, { executionProviders: ['wasm'] })
    const theirs = await plain.run(feeds)
    for (const name of plain.outputNames) {
      const [a, b] = [ours[name].data, theirs[name].data]
      check(a.length === b.length && a.every((v, i) => Object.is(v, b[i])), `${name} differs`)
    }
    await log(`${plain.outputNames.length} outputs are identical to onnxruntime-web alone`)
  }
}

try {
  const params = new URLSearchParams(location.search)
  const ort = await import(params.get('ort') ?? '/ort/ort.wasm.min.mjs')
  ort.env.wasm.numThreads = 1
  ort.env.logLevel = 'fatal'
  if (params.has('model')) {
    await testModel(ort, params.get('model'), params.get('graph'))
  } else {
    const litert = params.has('litert') && (await import('@litertjs/core'))
    if (litert) await litert.loadLiteRt('/npm/@litertjs/core/wasm/')
    else await log('LiteRT is skipped: it needs @litertjs/core next to onnxruntime-web')
    const adapter = await navigator.gpu?.requestAdapter()
    const gpu = adapter && (await import('/ort/ort.min.mjs'))
    if (gpu) gpu.env.logLevel = 'fatal'
    await log(gpu ? `WebGPU: ${adapter.info.vendor} ${adapter.info.architecture}` : 'WebGPU is skipped: there is no adapter')
    const webnn = await navigator.ml?.createContext({ deviceType: 'cpu' }).then(() => import('/ort/ort.all.min.mjs'), () => undefined)
    if (webnn) webnn.env.wasm.numThreads = 1
    if (webnn) webnn.env.logLevel = 'fatal'
    else await log('WebNN is skipped: this browser does not have it')
    for (const build of ['jspi', 'asyncify']) {
      if (webnn) await testWebNn({ ort: webnn, build, createRuntime, AutoCache, fixture, check, log })
      if (gpu) await testWebGpu({ ort: gpu, build, createRuntime, AutoCache, fixture, check, fails, log })
      await testBuild(ort, build)
      await testOnnxPipelines(ort, build)
      if (litert) await testLiteRt(litert, build)
    }
  }
  await fetch('/result', { method: 'POST', body: 'ok' })
} catch (e) {
  await fetch('/result', { method: 'POST', body: `FAILED: ${e.stack ?? e}` })
}
