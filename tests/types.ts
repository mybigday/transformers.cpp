// Only compiled, by packages/test.sh: what the types of the packages have to accept and to refuse.
import { AutoCache, type Cache, createRuntime as node, DynamicCache, type FileInput, StaticCache, type Pipeline, type Task, type Tasks, type TextGenerationOptions } from '@fugood/transformers.node'
import { createRuntime as rn, type RuntimeOptions } from 'transformers.rn'
import { AutoCache as WebCache, createRuntime as web, type Message, type SpeechEvent, type Pipeline as WebPipeline } from 'transformers.wasm'
import * as ort from 'onnxruntime-web'

type Same<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false
const same = <A, B>(_: Same<A, B>) => {}

export async function native(options: RuntimeOptions) {
  const model = await (await node(options)).open('dir')
  await (await rn()).open('dir')

  const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8', providers: ['CoreML', { name: 'QNN', options: { a: 'b' } }] })
  const { text, chunks } = await transcribe({ $file: 'a.wav' }, { language: 'en', return_timestamps: 'word', signal: new AbortController().signal })
  same<typeof text, string>(true)
  same<typeof chunks, { text: string; timestamp: [number, number] }[] | undefined>(true)
  const many = await transcribe([{ $file: 'a.wav' }, { data: new Float32Array(1), sampling_rate: 16000 }])
  same<(typeof many)[number]['text'], string>(true)
  await transcribe({ $file: 'a.wav' }, { num_beams: 4, hotwords: ['Ravenscourt'], hotwords_score: 2 })
  // @ts-expect-error
  await transcribe({ $file: 'a.wav' }, { hotwords: 'Ravenscourt' })
  // @ts-expect-error
  await transcribe('a.wav')
  // @ts-expect-error
  await transcribe({ $file: 'a.wav' }, { return_timestamp: true })
  // @ts-expect-error
  transcribe.stream(16000)

  // @ts-expect-error
  await model.pipeline('no-such-task')
  // @ts-expect-error
  await model.pipeline('text-generation', { dtypes: 'q8' })

  const label = await model.pipeline('zero-shot-image-classification')
  await label({ $file: 'a.png' }, { candidate_labels: ['cat'] })
  // @ts-expect-error
  await label({ $file: 'a.png' })

  const speak = await model.pipeline('text-to-audio')
  const speaker = await speak.createSpeaker({ $file: 'a.wav' }, { path: 'a.speaker' })
  same<typeof speaker, Uint8Array>(true)
  await speak('Hello', { speaker, seed: 1 })
  await speak('Hello', { speaker: { $file: 'a.speaker' }, exaggeration: 0.7 })
  await speak('Hello', { voice: 'af_heart' })
  // @ts-expect-error
  await speak('Hello', { speaker: 'af_heart' })
  // @ts-expect-error
  transcribe.createSpeaker({ $file: 'a.wav' })

  const chat = await model.pipeline('text-generation')
  const cache = new AutoCache()
  await chat('Hello', { cache })
  same<typeof cache.reused, number>(true)
  const bytes = await cache.save()
  same<typeof bytes, Uint8Array>(true)
  const written = await cache.save({ path: 'a.safetensors' })
  same<typeof written, void>(true)
  const fixed = await StaticCache.load({ $file: 'a.safetensors' }, { max_cache_len: 8 })
  same<typeof fixed, StaticCache>(true)
  const kept: Cache = await DynamicCache.load(bytes)
  await chat('Hello', { cache: kept })
  // @ts-expect-error
  await transcribe('Hello', { cache })

  // Names that a program may write itself
  const any: Pipeline = transcribe
  const given: FileInput = { $file: 'a.wav' }
  const more: TextGenerationOptions = { max_new_tokens: 1, on_text: (t, i) => t.length + i < 9 }
  const task = 'summarization' as Task
  await (await model.pipeline(task))('text')
  const generic = async <T extends Task>(name: T): Promise<Pipeline<T>> => model.pipeline(name)
  const labels = await (await generic('image-classification'))({ $file: 'a.png' })
  same<typeof labels, Tasks['image-classification']['output']>(true)
  return [await any('x', { anything: 1 }), given, more]
}

interface MyMessage {
  role: 'user' | 'assistant'
  content: string
}

export async function page(image: ImageData, mine: MyMessage[]) {
  const model = await (await web({ ort })).open('a.gtuf', { fetch: { headers: {} } })
  const chat = await model.pipeline('text-generation', { providers: ['webgpu', { name: 'webnn', deviceType: 'gpu' }], intra_op_threads: 2 })
  const one = await chat(mine, { max_new_tokens: 8, cache: new WebCache() })
  same<typeof one.text, string>(true)
  same<typeof one.message, Message | undefined>(true)
  const two = await chat([mine, [{ role: 'user', content: 'Hi' }]])
  same<typeof two, (typeof one)[]>(true)
  await chat({ messages: mine, tools: [{ type: 'function' }], add_generation_prompt: true })
  // @ts-expect-error
  await chat(mine, { max_new_tokenz: 8 })
  const cache = await WebCache.load(await new WebCache().save())
  // @ts-expect-error: there are no files
  await cache.save({ path: 'a.safetensors' })
  // @ts-expect-error: there are no files
  await WebCache.load({ $file: 'a.safetensors' })

  const detect = await model.pipeline('object-detection')
  const [first] = await detect(image, { threshold: 0.5 })
  same<typeof first.box.xmin, number>(true)
  // @ts-expect-error: there are no files
  await detect({ $file: 'a.png' })

  const describe = await model.pipeline('image-text-to-text')
  await describe({ messages: [{ role: 'user', content: [{ type: 'image' }, { type: 'text', text: 'What is it?' }] }], images: [image], add_generation_prompt: true })
  const speak = await model.pipeline('text-to-audio')
  await speak('Hello', { speaker_embeddings: new Float32Array(1) })
  await speak('Hello', { speaker: await speak.createSpeaker({ data: new Float32Array(1), sampling_rate: 24000 }) })
  // @ts-expect-error: there are no files
  await speak('Hello', { speaker: { $file: 'a.speaker' } })

  const decide = await model.pipeline('decision')
  const { answers } = await decide({ state: 'text', questions: { ok: { type: 'noul', instructions: 'Is it?' }, level: { type: 'score', instructions: 'How?', criteria: ['a', 'b'] } } })
  if (answers.ok.type === 'noul') same<typeof answers.ok.noul, number>(true)

  const listen = await (await model.pipeline('voice-activity-detection')).stream(16000, { threshold: 0.4 })
  const { events } = await listen.push(new Float32Array(512))
  same<typeof events, SpeechEvent[]>(true)

  const session = await model.load('onnx/model.onnx', { output_location: 'gpu-buffer' })
  const { logits } = await session.run({ input_ids: new ort.Tensor('int64', [1n], [1, 1]) })
  logits.dispose?.()
  const any: WebPipeline = chat
  return [any, logits as ort.Tensor]
}
