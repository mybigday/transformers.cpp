// For browsers (page.mjs) and Node.js (node.mjs)

// onnxruntime that notes where the caches are that a run gets, and which tensors at `location` are not freed yet
function watch(ort, location) {
  const made = new Set()
  const caches = []
  const rows = new Set() // of the logits of each run
  const { InferenceSession } = ort
  const watched = {
    ...ort,
    InferenceSession: {
      create: async (...args) => {
        const session = await InferenceSession.create(...args)
        const run = session.run.bind(session)
        session.run = async (feeds, ...rest) => {
          for (const [name, t] of Object.entries(feeds)) if (name.startsWith('past') && t.dims[2] > 0) caches.push(t.location)
          const outputs = await run(feeds, ...rest)
          if (outputs.logits?.dims.length === 3) rows.add(outputs.logits.dims[1])
          for (const t of Object.values(outputs)) {
            if (t.location !== location) continue
            made.add(t)
            const dispose = t.dispose.bind(t)
            t.dispose = () => (made.delete(t), dispose())
          }
          return outputs
        }
        return session
      },
    },
  }
  return { watched, made, caches, rows }
}

async function openDecoder(rt, graph) {
  const vocab = Object.fromEntries(Array.from({ length: 32 }, (_, i) => [`w${i}`, i]))
  const json = (value) => new Blob([JSON.stringify(value)])
  return rt.open({
    'config.json': json({ model_type: 'gpt2', architectures: ['GPT2LMHeadModel'], max_position_embeddings: 32 }),
    'tokenizer.json': json({ added_tokens: [], pre_tokenizer: { type: 'WhitespaceSplit' }, model: { type: 'WordLevel', unk_token: 'w0', vocab } }),
    'onnx/model.onnx': graph,
  })
}

// All of the caches since the last time
const checkCaches = (check, caches, location, what) => {
  const found = new Set(caches.splice(0))
  check(found.size === 1 && found.has(location), `${what}: the caches are in ${found.size ? [...found] : 'no run'}`)
}

// What the next run needs stays on the GPU, and is freed after that.
export async function testWebGpu({ ort, build, createRuntime, AutoCache, fixture, check, fails, log }) {
  const { watched, made, caches, rows } = watch(ort, 'gpu-buffer')
  const rt = await createRuntime({ ort: watched, build })
  const model = await openDecoder(rt, await fixture('generation/growing.onnx'))
  const onGpu = (what) => checkCaches(check, caches, 'gpu-buffer', what)
  const [generate, onCpu] = [await model.pipeline('text-generation', { providers: ['webgpu'] }), await model.pipeline('text-generation')]
  const options = { max_new_tokens: 8 }
  const { ids } = await generate('w1 w2 w3', options)
  check(`${ids}` === '27,29,24,13,18,19,20,12', `ids ${ids}`)
  onGpu('greedy')
  check(`${[...rows]}` === '1', `logits of ${[...rows]} positions`)
  const beams = await generate('w1 w2 w3', { ...options, num_beams: 3 })
  onGpu('beam search')
  check(`${beams.ids}` === `${(await onCpu('w1 w2 w3', { ...options, num_beams: 3 })).ids}`, `beam search: ${beams.ids}`)
  caches.length = 0
  const cache = new AutoCache()
  await generate('w1 w2 w3', { ...options, cache })
  caches.length = 0
  const other = await generate('w1 w2 w5', { ...options, cache }) // the cache is cut
  onGpu('a cache that is cut')
  await cache.release()
  check(`${other.ids}` === `${(await onCpu('w1 w2 w5', options)).ids}`, `a cache that is cut: ${other.ids}`)
  await generate.release()
  await onCpu.release()
  check(made.size === 0, `${made.size} tensors are left on the GPU`)

  // Pages get tensors on the CPU, unless they ask for others.
  const feeds = { ids: new ort.Tensor('int64', BigInt64Array.of(5n), [1]) }
  const graph = await rt.open({ 'inline.onnx': await fixture('inline.onnx') })
  const usual = await graph.load('inline.onnx', { providers: ['webgpu'] })
  check((await usual.run(feeds)).y.location === 'cpu', 'the usual location')
  const asked = await graph.load('inline.onnx', { providers: ['webgpu'], output_location: 'gpu-buffer' })
  const { y } = await asked.run(feeds)
  check(y.location === 'gpu-buffer' && made.has(y), 'the location that was asked for')
  check((await y.getData())[31] === 531, 'data of the GPU')
  y.dispose()
  await fails(graph.load('inline.onnx', { output_location: 'disk' }), "not 'disk'")
  await usual.release()
  await asked.release()
  await graph.close()
  await model.close()
  check(made.size === 0 && rt.heldObjects === 0, `${made.size} tensors and ${rt.heldObjects} objects are leaked`)
  await log(`${build}: WebGPU ok`)
}

// The same with WebNN, which takes only graphs whose sizes are all known.
export async function testWebNn({ ort, build, createRuntime, AutoCache, fixture, check, log }) {
  const { watched, made, caches, rows } = watch(ort, 'ml-tensor')
  const rt = await createRuntime({ ort: watched, build })
  let dispatched = 0
  const { dispatch } = MLContext.prototype
  MLContext.prototype.dispatch = function (...args) {
    dispatched++
    return dispatch.apply(this, args)
  }
  try {
    for (const [name, location] of [['fixed', 'ml-tensor'], ['growing', 'cpu']]) {
      const model = await openDecoder(rt, await fixture(`generation/${name}.onnx`))
      dispatched = 0
      const generate = await model.pipeline('text-generation', { providers: [{ name: 'webnn', options: { deviceType: 'cpu' } }] })
      const cache = new AutoCache()
      const { ids } = await generate('w1 w2 w3', { max_new_tokens: 8, cache })
      check(`${ids}` === '27,29,24,13,18,19,20,12', `${name}: ids ${ids}`)
      if (name === 'fixed') check(`${caches.splice(0, 2)}` === 'cpu,cpu', 'the empty cache of the first run')
      checkCaches(check, caches, location, name)
      check(`${[...rows]}` === '1', `${name}: logits of ${[...rows]} positions`)
      check(dispatched > 0, `${name}: WebNN ran nothing`)
      const onCpu = await model.pipeline('text-generation')
      const expected = await onCpu('w1 w2 w5', { max_new_tokens: 8 })
      caches.length = 0
      const other = await generate('w1 w2 w5', { max_new_tokens: 8, cache }) // the cache is cut
      checkCaches(check, caches, location, `${name}, cut`)
      check(`${other.ids}` === `${expected.ids}`, `${name}, cut: ${other.ids}, not ${expected.ids}`)
      await cache.release()
      await generate.release()
      await onCpu.release()
      await model.close()
    }
  } finally {
    MLContext.prototype.dispatch = dispatch
  }
  const graph = await rt.open({ 'fixed.onnx': await fixture('generation/fixed.onnx') })
  const session = await graph.load('fixed.onnx', { providers: ['webnn'], output_location: 'ml-tensor' })
  const feeds = Object.fromEntries(session.inputs.map(({ name, type, shape }) => [name, type === 'int64' ? new ort.Tensor(type, [1n], shape) : new ort.Tensor(type, new Float32Array(shape.reduce((a, d) => a * d)), shape)]))
  const outputs = await session.run(feeds)
  check(Object.values(outputs).every((t) => t.location === 'ml-tensor' && made.has(t)), 'the location that was asked for')
  check((await outputs.logits.getData()).every(Number.isFinite), 'data of WebNN')
  for (const t of Object.values(outputs)) t.dispose()
  await session.release()
  await graph.close()
  check(made.size === 0 && rt.heldObjects === 0, `${made.size} tensors and ${rt.heldObjects} objects are leaked`)
  await log(`${build}: WebNN ok`)
}
