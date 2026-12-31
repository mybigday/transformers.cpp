// The Node.js binding with small graphs: npm run build:node && npm run test:node
import assert from 'node:assert/strict'
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { createRequire } from 'node:module'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const binding = createRequire(import.meta.url)(process.env.TFCPP_TEST_PACKAGE ?? '../../bindings/node') // or the directory of an installed package
const { AutoCache, DynamicCache, StaticCache } = binding
const IDS = [27, 29, 24, 13, 18, 19, 20, 12] // as natively
const provider = process.env.TFCPP_TEST_PROVIDER ?? 'CPU'
const options = { max_new_tokens: 8 }
let dir
let runtime
let model
let generate

before(async () => {
  dir = mkdtempSync(join(tmpdir(), 'tfcpp-模型-')) // paths are UTF-8
  mkdirSync(join(dir, 'onnx'))
  cpSync(join(here, '../fixtures/generation/growing.onnx'), join(dir, 'onnx/model.onnx'))
  const json = (name, value) => writeFileSync(join(dir, name), JSON.stringify(value))
  const vocab = Object.fromEntries(Array.from({ length: 32 }, (_, i) => [`w${i}`, i]))
  json('config.json', { model_type: 'gpt2', architectures: ['GPT2LMHeadModel'], max_position_embeddings: 32 })
  json('tokenizer.json', { added_tokens: [], pre_tokenizer: { type: 'WhitespaceSplit' }, model: { type: 'WordLevel', unk_token: 'w0', vocab } })
  json('tokenizer_config.json', { chat_template: '{% for m in messages %}{{ m.content }}{% endfor %}{% for t in tools or [] %} {{ t.name }}{% endfor %}{% if add_generation_prompt %} w3{% endif %}' })
  runtime = await binding.createRuntime({ library: process.env.TFCPP_ORT_LIBRARY })
  model = await runtime.open(dir)
  generate = await model.pipeline('text-generation', { providers: [provider], intra_op_threads: 1 })
})
after(async () => {
  await generate?.release()
  await model?.close()
  rmSync(dir, { recursive: true, force: true })
})

test('files', async () => {
  assert.ok(model.files.some((f) => f.name === 'onnx/model.onnx' && f.size > 0))
  assert.equal((await model.json('config.json')).model_type, 'gpt2')
  await assert.rejects(model.text('nope.json'), /nope\.json/)
})

test('one input, a batch, and calls at the same time', async () => {
  const one = await generate('w1 w2 w3', options)
  assert.deepEqual(one.ids, IDS)
  assert.equal(one.finish_reason, 'length')
  assert.deepEqual((await generate(['w1 w2 w3', 'w1 w2 w3'], options)).map((r) => r.ids), [IDS, IDS])
  const many = await Promise.all([1, 2, 3, 4, 5, 6].map(() => generate('w1 w2 w3', options)))
  for (const r of many) assert.deepEqual(r.ids, IDS)
})

test('a seed', async () => {
  const ids = async (seed) => (await generate(Array(4).fill('w1 w2 w3'), { max_new_tokens: 20, do_sample: true, temperature: 5, seed })).map((r) => r.ids)
  const first = await ids(1)
  assert.deepEqual(await ids(1), first)
  assert.notDeepEqual(await ids(2), first)
  await assert.rejects(ids(1.5), /seed/)
})

test('chats', async () => {
  const messages = [{ role: 'user', content: 'w1' }]
  const chat = { messages, tools: [{ name: 'w2' }], add_generation_prompt: true }
  assert.equal(await model.chatText(chat), 'w1 w2 w3')
  assert.equal(await model.chatText(messages), 'w1')
  assert.deepEqual((await generate(chat, options)).ids, IDS)
})

test('text as it is made', async () => {
  let text = ''
  const whole = await generate('w1 w2 w3', { ...options, on_text: (part) => void (text += part) })
  assert.equal(text, whole.text)
  await assert.rejects(generate('w1 w2 w3', { ...options, on_text: () => { throw new Error('of the app') } }), /of the app/)
  await assert.rejects(generate('w1', { ...options, signal: AbortSignal.abort() }), { name: 'AbortError' })
  await assert.rejects(generate('w1', { ...options, signal: { aborted: true } }), { name: 'AbortError' }) // as in React Native
  assert.deepEqual((await generate('w1 w2 w3', options)).ids, IDS) // still works
})

test('a signal ends the runs that it has', async () => {
  const controller = new AbortController()
  const { signal } = controller
  const on_text = () => controller.abort() // the run goes on until it gets there
  const runs = [1, 2, 3].map(() => generate(Array(5000).fill('w1 w2 w3'), { max_new_tokens: 28, signal, on_text }))
  const [first, ...waiting] = await Promise.allSettled(runs)
  assert.equal(first.value.at(-1).finish_reason, 'cancelled')
  for (const { reason } of waiting) assert.equal(reason.name, 'AbortError') // they had not begun
  assert.deepEqual((await generate('w1 w2 w3', options)).ids, IDS)
})

test('errors', async () => {
  assert.throws(() => runtime.registerProvider('Nope', '/nope/libnope.so'), /nope/)
  await assert.rejects(model.pipeline('no-task'), /unknown task 'no-task'/)
  await assert.rejects(model.pipeline('text-generation', { providers: ['Nope'] }), /Nope/)
  await assert.rejects(generate('w1', { max_new_tokens: 'x' }), /number/)
  await assert.rejects(generate.stream(16000), /voice-activity-detection/)
  const once = await model.pipeline('text-generation')
  await once.release()
  await assert.rejects(once('w1'), /released/)
})

test('caches', async () => {
  const long = 'w1 w2 w3 w4 w5 w6'
  const other = await model.pipeline('text-generation', { providers: [provider] })
  const expected = (await generate(`${long} w7`, options)).ids
  for (const type of [AutoCache, DynamicCache]) {
    const cache = new type()
    assert.deepEqual([cache.implementation, cache.length, cache.reused], [type === AutoCache ? 'auto' : 'dynamic', 0, 0])
    await assert.rejects(cache.save(), /empty/)
    await generate(long, { ...options, cache })
    assert.deepEqual([cache.implementation, cache.reused], ['dynamic', 0])
    assert.deepEqual((await generate(`${long} w7`, { ...options, cache })).ids, expected)
    assert.equal(cache.reused, 6)
    await cache.clear()
    assert.equal(cache.length, 0)
    await cache.release()
    await cache.release()
    assert.throws(() => cache.length, /released/)
    await assert.rejects(generate(long, { ...options, cache }), /released/)
  }
  // Two chats in turn, each with its own, and both kinds of errors for what is no cache or for several texts
  const [a, b] = [new AutoCache(), new AutoCache()]
  await generate(long, { ...options, cache: a })
  await generate('w9 w8 w7 w6', { ...options, cache: b })
  assert.deepEqual((await generate(`${long} w7`, { ...options, cache: a })).ids, expected)
  assert.deepEqual([a.reused, b.length > 0], [6, true])
  await assert.rejects(generate(long, { ...options, cache: {} }), /must be an AutoCache/)
  await assert.rejects(generate([long, long], { ...options, cache: a }), /one text at a time/)
  await assert.rejects(generate(long, { ...options, reuse_cache: true }), /no option reuse_cache/)
  // release() comes after the calls that wait for it.
  const waiting = [generate(long, { ...options, cache: b }), generate(`${long} w7`, { ...options, cache: b })]
  await b.release()
  assert.deepEqual((await waiting[1]).ids, expected)
  // One call at a time
  const both = await Promise.allSettled(Array.from({ length: 40 }, (_, i) => (i % 2 ? other : generate)(long, { max_new_tokens: 20, cache: a })))
  for (const { reason } of both) assert.ok(!reason || /in use/.test(reason.message), reason?.message)
  await a.release()
  await other.release()
})

test('a StaticCache', { skip: provider !== 'CPU' }, async () => {
  const open = async (graph) => {
    const repo = join(dir, graph)
    mkdirSync(join(repo, 'onnx'), { recursive: true })
    for (const name of ['config.json', 'tokenizer.json', 'tokenizer_config.json']) cpSync(join(dir, name), join(repo, name))
    cpSync(join(here, `../fixtures/generation/${graph}.onnx`), join(repo, 'onnx/model.onnx'))
    const opened = await runtime.open(repo)
    return { opened, run: await opened.pipeline('text-generation', { providers: [provider] }) }
  }
  const [shared, fixed] = [await open('shared'), await open('static')]
  const ends = async (run, cache, count) => {
    const { ids, finish_reason } = await run('w1 w2 w3', { max_new_tokens: 28, cache })
    assert.deepEqual([ids.length, finish_reason, cache.implementation], [count, 'length', 'static'])
    await cache.release()
  }
  await ends(shared.run, new StaticCache({ max_cache_len: 10 }), 7)
  await ends(fixed.run, new StaticCache({ max_cache_len: 10 }), 7)
  await ends(fixed.run, new StaticCache(), 21) // what the graph has room for
  await ends(fixed.run, new AutoCache(), 21)
  await assert.rejects(shared.run('w1', { cache: new StaticCache() }), /needs max_cache_len/)
  await assert.rejects(fixed.run('w1', { cache: new DynamicCache() }), /needs a StaticCache/)
  await ends(generate, new StaticCache({ max_cache_len: 10 }), 7) // on the CPU, its attention becomes one operator, which writes in place
  // From a file of another kind
  const cache = new DynamicCache()
  await shared.run('w1 w2 w3', { ...options, cache })
  const loaded = await StaticCache.load(await cache.save(), { max_cache_len: 16 })
  await shared.run('w1 w2 w3 w4', { ...options, cache: loaded })
  assert.deepEqual([loaded.reused, loaded.implementation], [3, 'static'])
  for (const { opened, run } of [shared, fixed]) {
    await run.release()
    await opened.close()
  }
})

test('a cache for later', { skip: provider !== 'CPU' }, async () => {
  const long = 'w1 w2 w3 w4 w5 w6'
  const other = await runtime.open(dir)
  const two = await other.pipeline('text-generation', { providers: [provider] })
  const cache = new AutoCache()
  await generate(long, { ...options, cache })
  const file = join(dir, '快取.safetensors')
  const bytes = await cache.save()
  assert.ok(bytes instanceof Uint8Array)
  assert.equal(await cache.save({ path: file }), undefined)
  assert.deepEqual(readFileSync(file), Buffer.from(bytes))
  for (const saved of [bytes, { $file: file }]) {
    const loaded = await AutoCache.load(saved)
    assert.ok(loaded instanceof AutoCache && loaded.length === cache.length)
    if (saved === bytes) bytes.fill(0) // it is not needed any more
    const again = await two(`${long} w7`, { ...options, cache: loaded })
    assert.equal(loaded.reused, 6)
    assert.deepEqual(again.ids, (await generate(`${long} w7`, options)).ids)
    await loaded.release()
  }
  await assert.rejects(AutoCache.load(new Uint8Array(20)), /cannot load the cache/)
  await assert.rejects(AutoCache.load('text'), /is loaded from the bytes/)

  const repo = join(dir, 'other')
  mkdirSync(join(repo, 'onnx'), { recursive: true })
  for (const name of ['config.json', 'tokenizer.json', 'tokenizer_config.json']) cpSync(join(dir, name), join(repo, name))
  cpSync(join(here, '../fixtures/generation/shared.onnx'), join(repo, 'onnx/model.onnx'))
  const another = await runtime.open(repo)
  const wrong = await another.pipeline('text-generation', { providers: [provider] })
  const loaded = await AutoCache.load({ $file: file })
  await assert.rejects(wrong(long, { ...options, cache: loaded }), /another model/)
  await loaded.clear()
  await wrong(long, { ...options, cache: loaded })
  for (const thing of [cache, loaded, two, wrong]) await thing.release()
  await other.close()
  await another.close()
})

test('speech recognition gets its options', async () => {
  const repo = join(dir, 'ctc')
  mkdirSync(join(repo, 'onnx'), { recursive: true })
  cpSync(join(here, '../fixtures/speech/ctc.onnx'), join(repo, 'onnx/model.onnx'))
  const json = (name, value) => writeFileSync(join(repo, name), JSON.stringify(value))
  json('config.json', { model_type: 'wav2vec2', architectures: ['Wav2Vec2ForCTC'], pad_token_id: 0 })
  json('preprocessor_config.json', { feature_extractor_type: 'Wav2Vec2FeatureExtractor', sampling_rate: 16000, do_normalize: false })
  json('tokenizer.json', { added_tokens: [], decoder: { type: 'CTC', pad_token: '_', word_delimiter_token: '|', cleanup: false }, model: { type: 'WordLevel', unk_token: '_', vocab: { _: 0, a: 1, b: 2, '|': 3 } } })
  const speech = await runtime.open(repo)
  const transcribe = await speech.pipeline('automatic-speech-recognition', { providers: [provider] })
  const audio = { data: Float32Array.from([1, 0, 2].flatMap((id) => [0, 1, 2, 3].map((i) => Number(i === id)))), sampling_rate: 16000 }
  assert.equal((await transcribe(audio, { num_beams: 1, hotwords: [], hotwords_score: 2 })).text, 'ab')
  await assert.rejects(transcribe(audio, { hotwords: ['ab'] }), /does not support hotwords/)
  await assert.rejects(transcribe(audio, { num_beams: 2 }), /no beam search/)
  await assert.rejects(transcribe(audio, { hotwords: 'ab' }), /array/)
  await assert.rejects(transcribe(audio, { cache: new AutoCache() }), /automatic-speech-recognition does not take a cache/)
  await transcribe.release()
  await speech.close()
})

test('voices by name, and speakers', async () => {
  const repo = join(dir, 'speech')
  for (const name of ['onnx', 'voices']) mkdirSync(join(repo, name), { recursive: true })
  cpSync(join(here, '../fixtures/speech/style.onnx'), join(repo, 'onnx/model.onnx'))
  const json = (name, value) => writeFileSync(join(repo, name), JSON.stringify(value))
  json('config.json', { model_type: 'style_text_to_speech_2' })
  json('tokenizer.json', { added_tokens: [], pre_tokenizer: { type: 'WhitespaceSplit' }, model: { type: 'WordLevel', unk_token: 'a', vocab: { a: 0 } } })
  json('tokenizer_config.json', {})
  const voice = (first) => new Float32Array(256).fill(first)
  writeFileSync(join(repo, 'voices/amy.bin'), voice(0.25))
  writeFileSync(join(repo, 'voices/bob.bin'), voice(0.5))
  const speech = await runtime.open(repo)
  const speak = await speech.pipeline('text-to-audio', { providers: [provider] })
  const samples = async (options) => [...(await speak('a a a', options)).data]
  assert.deepEqual(await samples({ voice: 'amy' }), [0.25, 0.25, 1])
  assert.deepEqual(await samples({ voice: 'bob', speed: 2 }), [0.5, 0.5, 2])
  assert.deepEqual(await samples({ speaker_embeddings: voice(0.75) }), [0.75, 0.75, 1])
  await assert.rejects(samples({ voice: 'dan' }), /no voice 'dan', only: amy, bob/)
  await assert.rejects(samples({ speaker: { $file: join(repo, 'voices/amy.bin') } }), /cannot load the speaker/)
  await assert.rejects(samples({ speaker: new Uint8Array(3) }), /cannot load the speaker: the file is too short/)
  await assert.rejects(speak.createSpeaker({ data: new Float32Array(3), sampling_rate: 24000 }), /does not speak like a recording/)
  await assert.rejects(generate.createSpeaker({ data: new Float32Array(3), sampling_rate: 24000 }), /only text-to-audio/)
  await speak.release()
  await speech.close()
})
