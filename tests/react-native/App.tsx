// The React Native binding with a small graph, as tests/node/test.mjs. run.mjs starts it and gets the result.
import React, { useEffect, useState } from 'react'
import { Text } from 'react-native'
// @ts-ignore
import { AutoCache, createRuntime, DynamicCache, StaticCache } from 'transformers.rn'

const HOST = 'http://localhost:8099'
const IDS = '27,29,24,13,18,19,20,12' // as natively
const options = { max_new_tokens: 8 }

const check = (ok: unknown, what: string) => {
  if (!ok) throw new Error(`wrong: ${what}`)
}
const rejects = async (work: () => unknown, message: RegExp) => {
  let error: any
  try {
    await work()
  } catch (e) {
    error = e
  }
  check(error && message.test(error.message), `${message} is ${error?.message}`)
}

const run = async (dir: string) => {
  const runtime = await createRuntime()
  const model = await runtime.open(dir)
  const generate = await model.pipeline('text-generation', { providers: ['CPU'], intra_op_threads: 1 })
  const works = async () => check(String((await generate('w1 w2 w3', options)).ids) === IDS, 'ids')
  await works()
  await Promise.all([1, 2, 3, 4].map(works))
  check((await model.json('config.json')).model_type === 'gpt2', 'config.json')
  check((await model.chatText([{ role: 'user', content: 'w1' }])) === 'w1', 'chat')

  let text = ''
  const whole = await generate('w1 w2 w3', { ...options, on_text: (part: string) => void (text += part) })
  check(text === whole.text, 'text as it is made')
  const ofApp = () => {
    throw new Error('of the app')
  }
  await rejects(() => generate('w1 w2 w3', { ...options, on_text: ofApp }), /of the app/)

  const controller = new AbortController()
  const long = { max_new_tokens: 28, signal: controller.signal, on_text: () => controller.abort() }
  const [first, waiting]: any = await Promise.allSettled([1, 2].map(() => generate(Array(5000).fill('w1 w2 w3'), long)))
  check(first.value?.at(-1).finish_reason === 'cancelled', 'the run that is stopped')
  check(waiting.reason?.name === 'AbortError', 'the run that waits')

  const cache = new AutoCache()
  const expected = String((await generate('w1 w2 w3 w4', { ...options, cache })).ids)
  const path = `${dir}/saved.safetensors`
  const saved = await cache.save()
  await cache.save({ path })
  for (const file of [saved, { $file: path }]) {
    const loaded = await DynamicCache.load(file)
    const again = await generate('w1 w2 w3 w4', { ...options, cache: loaded })
    check(loaded.reused === 3 && loaded.implementation === 'dynamic' && String(again.ids) === expected, `a cache for later: ${loaded.reused} ${again.ids}`)
    await loaded.release()
  }
  await cache.clear()
  await rejects(() => cache.save(), /is empty/)
  const small = new StaticCache({ max_cache_len: 6 })
  const { ids } = await generate('w1 w2 w3', { max_new_tokens: 8, cache: small })
  check(ids.length === 3 && small.implementation === 'static', `a StaticCache: ${ids}`)
  await small.release()
  await cache.release()
  await rejects(() => generate('w1', { cache }), /released/)

  await rejects(() => model.text('nope.json'), /nope\.json/)
  await rejects(() => runtime.open(`${dir}/nope.gtuf`), /nope\.gtuf/)
  await rejects(async () => runtime.registerProvider('Nope', '/nope/libnope.so'), /nope/)
  await rejects(() => model.pipeline('no-task'), /unknown task 'no-task'/)
  await rejects(() => generate('w1', { max_new_tokens: 'x' }), /number/)
  await works()
  await generate.release()
  await rejects(() => generate('w1'), /released/)
  await model.close()
  return `ok with ONNX Runtime ${runtime.version}`
}

export default function App() {
  const [state, setState] = useState('running')
  useEffect(() => {
    fetch(`${HOST}/dir`)
      .then((r) => r.text())
      .then(run)
      .catch((e) => `failed: ${e?.message}\n${e?.stack}`)
      .then((result) => {
        setState(result)
        return fetch(`${HOST}/result`, { method: 'POST', body: result })
      })
  }, [])
  return <Text style={{ margin: 60 }}>{state}</Text>
}
