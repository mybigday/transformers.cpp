/**
 * transformers.cpp for the Web. Runs models with the runtime that the page already has: onnxruntime-web for .onnx files, and
 * LiteRT.js for .tflite files.
 *
 * ```js
 * import * as ort from 'onnxruntime-web'
 * const rt = await createRuntime({ ort })
 * const model = await rt.open(fileOrUrl)              // GTUF, or { 'config.json': Blob, ... }
 * const classify = await model.pipeline('text-classification')
 * const labels = await classify('I love this!')
 *
 * import * as litert from '@litertjs/core'
 * await litert.loadLiteRt('/path/to/@litertjs/core/wasm/')
 * const rt = await createRuntime({ litert })          // the rest is the same
 * ```
 *
 * Or only a graph:
 *
 * ```js
 * const session = await model.load('onnx/model_q4.onnx', { providers: ['webgpu'] })
 * const { logits } = await session.run({ input_ids: new ort.Tensor('int64', ...) })
 * ```
 * @module transformers
 */

/**
 * Where a file is.
 * @typedef {Blob | BufferSource | string | URL} Source
 */

/**
 * How a graph runs.
 * @typedef {object} SessionOptions
 * @property {(string | object)[]} [providers] Execution providers of the runtime, in order of preference.
 * @property {object} [config] Passed to the runtime as it is.
 */

/**
 * @typedef {object} LoadOnlyOptions
 * @property {'cpu' | 'gpu-buffer' | 'ml-tensor'} [output_location] Where onnxruntime-web leaves the outputs of a graph: `'cpu'` by default,
 *   `'gpu-buffer'` with WebGPU, or `'ml-tensor'` with WebNN. The page has to call `dispose()` of each tensor that is not on the CPU.
 *   Inputs can be there too: `ort.Tensor.fromGpuBuffer()` and `fromMLTensor()`. Pipelines keep on the device what the next run needs, such as key/value caches, without this.
 */

/**
 * How a graph is loaded.
 * @typedef {SessionOptions & LoadOnlyOptions} GraphOptions
 */

/**
 * @typedef {object} PipelineOnlyOptions
 * @property {string} [dtype] Which files to use, such as `'q8'`.
 * @property {string} [subfolder] Of the graphs; `'onnx'` by default.
 * @property {Record<string, string>} [graph_dtypes] The dtype of single graphs, by file name without the suffix.
 * @property {Record<string, Model>} [parts] Other opened models that this one needs.
 */

/**
 * How a pipeline is loaded.
 * @typedef {SessionOptions & PipelineOnlyOptions} PipelineOptions
 */

/**
 * Runs a task: `await run(input, options)`. An array of inputs gives an array of outputs. A chat is an array of messages. An image is
 * `{ data, width, height }` such as ImageData, and an audio `{ data: Float32Array, sampling_rate }`.
 *
 * Options have the names of transformers, such as `top_k` and `max_new_tokens`. `on_text(text, input)` gets text as it is made, and
 * ends it by returning false. `reuse_cache` keeps the cache of a chat for its next turn.
 *
 * An input that is a chat can also be `{ messages, tools, add_generation_prompt, ... }`, with what else its template takes.
 *
 * Voice activity detection also has `stream(sampling_rate, options)`, for audio that is still coming.
 *
 * Call `release()` when it is not needed any more.
 * @typedef {((input: any, options?: object) => Promise<any>) & { stream: (sampling_rate: number, options?: object) => Promise<SpeechStream>, release: () => Promise<void> }} Pipeline
 */

/**
 * Where someone speaks in audio that is still coming. Events are `{ type: 'start' | 'speech' | 'end', probability, samples, segment }`.
 * @typedef {object} SpeechStream
 * @property {(samples: Float32Array) => Promise<{ events: object[], speaking: boolean, time: number, probability: number }>} push Parts of any length.
 * @property {() => Promise<object>} finish The audio is over: returns what push() does, and is ready for another audio.
 * @property {(options: object) => Promise<void>} setOptions From the next frame on.
 * @property {() => Promise<void>} reset Forgets everything, for another audio.
 * @property {() => Promise<void>} release Frees it.
 */

/**
 * A graph that is loaded.
 * @typedef {object} Session
 * @property {object[]} inputs Name, type and shape of each input.
 * @property {object[]} outputs The same of each output.
 * @property {(feeds: Record<string, object>) => Promise<Record<string, object>>} run Takes and returns tensors by name.
 * @property {() => Promise<void>} release Frees it.
 */

/**
 * A model that is open.
 * @typedef {object} Model
 * @property {{ name: string, size: number }[]} files
 * @property {(name: string) => Promise<string>} text Reads a file as text.
 * @property {(name: string) => Promise<any>} json Reads a file as JSON.
 * @property {(file: string, options?: GraphOptions) => Promise<Session>} load Loads one graph.
 * @property {(task: string, options?: PipelineOptions) => Promise<Pipeline>} pipeline Makes a function that runs a task.
 * @property {(chat: object[] | object) => Promise<string>} chatText The text that the model gets for a chat, by its template.
 * @property {() => Promise<void>} close Frees it, except for what pipelines and sessions still need.
 */

// By onnx.TensorProto.DataType. `array` is undefined for types that ONNX Runtime Web has no array for.
const DTYPES = {
  1: ['float32', Float32Array],
  2: ['uint8', Uint8Array],
  3: ['int8', Int8Array],
  4: ['uint16', Uint16Array],
  5: ['int16', Int16Array],
  6: ['int32', Int32Array],
  7: ['int64', BigInt64Array],
  8: ['string'],
  9: ['bool', Uint8Array],
  10: ['float16', globalThis.Float16Array ?? Uint16Array],
  11: ['float64', Float64Array],
  12: ['uint32', Uint32Array],
  13: ['uint64', BigUint64Array],
}
const DTYPE_IDS = Object.fromEntries(Object.entries(DTYPES).map(([id, [name]]) => [name, Number(id)]))

// ---- files: { size, read(offset, n), slice(offset, n), blob() } ---------------------------------

class BlobFile {
  constructor(blob) {
    this.data = blob
    this.size = blob.size
  }
  async read(offset, n) {
    return new Uint8Array(await this.data.slice(offset, offset + n).arrayBuffer())
  }
  slice(offset, n) {
    return new BlobFile(this.data.slice(offset, offset + n))
  }
  async blob() {
    return this.data
  }
}

// A part of a remote file. Only what is used is downloaded.
class RemoteFile {
  constructor(url, init, start, size) {
    Object.assign(this, { url, init, start, size })
  }
  static async open(url, init) {
    // Asks for one byte, because servers do not always answer HEAD.
    const response = await fetchRange(url, init, 0, 1)
    const total = Number(response.headers.get('content-range')?.split('/')[1])
    await response.body?.cancel()
    if (!Number.isSafeInteger(total)) throw new Error(`${url}: the server does not tell the file size (Content-Range)`)
    return new RemoteFile(url, init, 0, total)
  }
  async read(offset, n) {
    if (this.downloaded) return new BlobFile(await this.downloaded).read(offset, n)
    return new Uint8Array(await (await fetchRange(this.url, this.init, this.start + offset, n)).arrayBuffer())
  }
  slice(offset, n) {
    return new RemoteFile(this.url, this.init, this.start + offset, n)
  }
  async blob() {
    if (this.size === 0) return new Blob([])
    this.downloaded ??= fetchRange(this.url, this.init, this.start, this.size)
      .then((response) => response.blob())
      .catch((error) => {
        this.downloaded = undefined // a later call may try again
        throw error
      })
    return this.downloaded
  }
}

async function fetchRange(url, init, start, n) {
  const headers = new Headers(init?.headers)
  headers.set('Range', `bytes=${start}-${start + n - 1}`)
  const response = await fetch(url, { ...init, headers })
  if (response.status === 206) return response
  await response.body?.cancel()
  throw new Error(response.ok ? `${url}: the server does not support range requests` : `${url}: HTTP ${response.status}`)
}

const isUrl = (source) => typeof source === 'string' || source instanceof URL

const openFile = (source, init) => {
  if (source instanceof Blob) return new BlobFile(source)
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) return new BlobFile(new Blob([source]))
  if (isUrl(source)) return RemoteFile.open(String(source), init)
  throw new TypeError('expected a Blob, a buffer or a URL')
}

// ---- what the C++ side calls (src/backend/web) --------------------------------------------------

// A tensor in memory: what C++ makes, and what LiteRT.js sessions take and return.
class PlainTensor {
  constructor(type, data, dims) {
    Object.assign(this, { type, data, dims })
  }
}

const bytesOf = (data) => new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
// -1 for what is not fixed. ONNX Runtime Web gives 2^32 - 1 for that when the dimension has no name.
const plainShape = (shape) => shape.map((d) => (typeof d === 'number' && d < 2 ** 32 - 1 ? d : -1))

class Host {
  constructor({ ort, litert }) {
    Object.assign(this, { ort, litert })
    this.objects = new Map()
    this.onDevice = new Map() // how many ids each tensor has that is ours and in a GPUBuffer or MLTensor
    this.copies = {} // graphs that return their input, by type; and the sessions of those that were used
    this.next = 1
  }
  add(object) {
    if (this.onDevice.has(object)) this.onDevice.set(object, this.onDevice.get(object) + 1)
    this.objects.set(this.next, object)
    return this.next++
  }
  get(id) {
    return this.objects.get(id)
  }
  // The page gets the object, and has to dispose() of it.
  take(id) {
    const object = this.objects.get(id)
    this.objects.delete(id)
    this.onDevice.delete(object)
    return object
  }
  free(id) {
    // Tensors may still be used by the page, but nobody else knows the sessions, and the tensors that never left.
    const object = this.objects.get(id)
    this.objects.delete(id)
    const ids = this.onDevice.get(object)
    if (ids > 1) this.onDevice.set(object, ids - 1)
    else if (this.onDevice.delete(object)) object.dispose()
    if (object instanceof OrtSession || object instanceof LiteRtSession) object.release()
  }
  // Whether the runtime is onnxruntime-node
  get onNode() {
    return Boolean(this.ort.env.versions?.node)
  }
  ortVersion() {
    return this.ort.env.versions?.web ?? this.ort.env.versions?.node ?? this.ort.env.versions?.common ?? ''
  }
  file(bytes) {
    return this.add(new BlobFile(new Blob([bytes])))
  }
  tensor(dtype, dims, bytes) {
    const [type, TypedArray] = DTYPES[dtype] ?? []
    if (!TypedArray) throw new Error(`tensors of type ${type ?? dtype} are not supported`)
    return this.add(new PlainTensor(type, new TypedArray(bytes.buffer), dims))
  }
  async download(id) {
    const tensor = this.get(id)
    return bytesOf(tensor instanceof PlainTensor ? tensor.data : await tensor.getData())
  }
  // Where the first provider can leave outputs, or undefined
  async deviceLocation([provider], half = false) {
    if (provider?.name === 'webgpu') return (await this.hasGpu()) ? 'gpu-buffer' : undefined
    if (provider?.name !== 'webnn' || !globalThis.navigator?.ml) return undefined
    if (!half) return 'ml-tensor'
    const { deviceType, powerPreference } = provider.options ?? {}
    const context = await navigator.ml.createContext({ deviceType, powerPreference })
    const { dataTypes } = context.opSupportLimits().output // onnxruntime-web fails in the first run for a type that is missing
    context.destroy?.()
    return dataTypes.includes('float16') ? 'ml-tensor' : undefined
  }
  // Without an adapter, onnxruntime-web goes on with the next provider, which has no such buffers.
  async hasGpu() {
    if (this.onNode) return true // it has its own, and fails without one
    const { adapter, device, powerPreference, forceFallbackAdapter } = this.ort.env.webgpu ?? {}
    return Boolean(adapter || device || (await globalThis.navigator?.gpu?.requestAdapter({ powerPreference, forceFallbackAdapter })))
  }
  // Tensor.getData() of onnxruntime-node ends the process for a tensor on the GPU, so a graph copies it.
  async dataOnNode(tensor) {
    const copy = this.copies[DTYPE_IDS[tensor.type]]
    if (!copy) throw new Error(`cannot read a tensor of type ${tensor.type} from the GPU`)
    copy.session ??= this.ort.InferenceSession.create(copy.model, { executionProviders: ['webgpu'] })
    return (await (await copy.session).run({ x: tensor })).y.data
  }
  async create(model, { data, providers, config, output_location: asked, fed_back: fedBack = [], copies = {} }) {
    for (const [type, bytes] of Object.entries(copies)) this.copies[type] ??= { model: Uint8Array.from(bytes) }
    const externalData = await Promise.all(data.map(async ({ path, id }) => {
      const blob = await this.get(id).blob()
      return { path, data: this.onNode ? new Uint8Array(await blob.arrayBuffer()) : blob } // which takes no Blob
    }))
    let preferredOutputLocation
    if (asked === 'auto' && fedBack.length) {
      const location = await this.deviceLocation(providers, fedBack.some(({ half }) => half))
      if (location) preferredOutputLocation = Object.fromEntries(fedBack.map(({ name }) => [name, location]))
    } else if (asked !== 'auto' && asked !== 'cpu' && (await this.deviceLocation(providers)) === asked) {
      preferredOutputLocation = asked
    }
    const session = await this.ort.InferenceSession.create(model, {
      executionProviders: providers.length ? providers.map(({ name, options }) => ({ name, ...options })) : [this.onNode ? 'cpu' : 'wasm'],
      ...(externalData.length && { externalData }),
      ...(preferredOutputLocation && { preferredOutputLocation }),
      extra: config,
    })
    const describe = (infos) =>
      infos.map(({ name, isTensor, type, shape }) => ({
        name,
        dtype: isTensor ? (DTYPE_IDS[type] ?? 0) : 0,
        shape: isTensor ? plainShape(shape) : [],
      }))
    return JSON.stringify({
      id: this.add(new OrtSession(this.ort, session)),
      inputs: describe(session.inputMetadata),
      outputs: describe(session.outputMetadata),
    })
  }
  async createLiteRt(id, { providers, threads }) {
    const accelerator = providers[0]?.name.toLowerCase().replace(/^(cpu|xnnpack)$/, 'wasm') ?? 'wasm'
    if (!['wasm', 'webgpu', 'webnn'].includes(accelerator)) throw new Error(`LiteRT.js has no provider '${providers[0].name}', only wasm, webgpu and webnn`)
    const model = new Uint8Array(await (await this.get(id).blob()).arrayBuffer())
    const compiled = await this.litert.loadAndCompile(model, { accelerator, ...(threads && { cpuOptions: { numThreads: threads } }) })
    const describe = (details) => details.map(({ name, dtype, shape }) => ({ name, dtype: DTYPE_IDS[dtype] ?? 0, shape: Array.from(shape) }))
    return JSON.stringify({
      id: this.add(new LiteRtSession(this.litert, compiled)),
      inputs: describe(compiled.getInputDetails()),
      outputs: describe(compiled.getOutputDetails()),
    })
  }
  async run(id, { feeds, wanted }) {
    const inputs = Object.fromEntries(Object.entries(feeds).map(([name, tensor]) => [name, this.get(tensor)]))
    const outputs = await this.get(id).run(inputs, wanted)
    for (const tensor of Object.values(outputs)) {
      if (tensor.location !== 'gpu-buffer' && tensor.location !== 'ml-tensor') continue
      this.onDevice.set(tensor, 0)
      if (this.onNode) {
        tensor.getData = async (release) => {
          const values = await this.dataOnNode(tensor)
          if (release) tensor.dispose()
          return values
        }
      }
    }
    return JSON.stringify(
      Object.entries(outputs).map(([name, tensor]) => ({
        name,
        on_device: this.onDevice.has(tensor),
        id: this.add(tensor),
        dtype: DTYPE_IDS[tensor.type] ?? 0,
        shape: tensor.dims,
      })),
    )
  }
}

class OrtSession {
  constructor(ort, session) {
    Object.assign(this, { ort, session })
  }
  run(inputs, wanted) {
    const feeds = Object.fromEntries(
      Object.entries(inputs).map(([name, t]) => [name, t instanceof PlainTensor ? new this.ort.Tensor(t.type, t.data, t.dims) : t]),
    )
    return wanted.length ? this.session.run(feeds, wanted) : this.session.run(feeds)
  }
  release() {
    this.session.release()
  }
}

class LiteRtSession {
  constructor(litert, model) {
    Object.assign(this, { litert, model })
  }
  async run(inputs, wanted) {
    for (const { name, dtype, shape } of this.model.getInputDetails()) {
      const t = inputs[name]
      if (!t) throw new Error(`the graph needs the input '${name}'`)
      if (t.type !== dtype || t.dims.length !== shape.length || t.dims.some((d, i) => d !== shape[i]))
        throw new Error(`the input '${name}' is ${t.type} [${t.dims}], and the graph takes ${dtype} [${shape}]`)
    }
    // Its tensors are freed by hand, so none of them leaves this function.
    const held = []
    try {
      const feeds = {}
      for (const [name, t] of Object.entries(inputs)) held.push((feeds[name] = new this.litert.Tensor(t.data, t.dims, t.type)))
      const results = await this.model.run(feeds)
      held.push(...Object.values(results))
      const out = {}
      for (const [name, t] of Object.entries(results)) {
        if (wanted.length && !wanted.includes(name)) continue
        out[name] = new PlainTensor(t.dtype, (await t.data()).slice(), Array.from(t.shape))
      }
      return out
    } finally {
      for (const t of held) if (!t.deleted) t.delete()
    }
  }
  release() {
    this.model.delete()
  }
}

// ---- the API ------------------------------------------------------------------------------------

// The C++ functions that may wait for JavaScript; the same as JSPI_EXPORTS in CMakeLists.txt.
const ASYNC = new Set(['tfcpp_open_gtuf', 'tfcpp_text', 'tfcpp_load', 'tfcpp_run', 'tfcpp_pipeline', 'tfcpp_pipeline_run', 'tfcpp_chat_text', 'tfcpp_stream', 'tfcpp_stream_push'])

// The bytes of a typed array, as C++ reads files
const dataFile = (array) => new BlobFile(new Blob([array]))
const isChat = (input) => Array.isArray(input) && input.length > 0 && input[0]?.role !== undefined

const allProviders = (providers) => providers.map((p) => (typeof p === 'string' ? { name: p } : p))
const POINTER = Symbol('pointer')

/**
 * What {@link createRuntime} returns.
 * @hideconstructor
 */
export class Runtime {
  #module
  #host
  #last = Promise.resolve()

  constructor(module, host) {
    this.#module = module
    this.#host = host
  }

  // Calls a C++ function. Calls run one after another: those that wait for JavaScript keep their data on the one C++ stack, which a second call would overwrite.
  #call(name, returns, types, args) {
    const result = this.#last.then(async () => {
      const value = await this.#module.ccall(name, 'number', types, args, { async: ASYNC.has(name) })
      if (value === 0) throw new Error(this.#string(this.#module._tfcpp_error()))
      return returns === 'string' ? this.#string(value) : value
    })
    this.#last = result.catch(() => {})
    return result
  }

  // After the calls that are in progress, which may use what is freed.
  #free(name, pointer) {
    this.#last = this.#last.then(() => this.#module[name](pointer))
    return this.#last
  }

  #string(pointer) {
    const text = this.#module.UTF8ToString(pointer)
    this.#module._free(pointer)
    return text
  }

  /**
   * Opens a model.
   * @param {Source | Record<string, Source>} source A GTUF file, or the files of a repo by name.
   * @param {{ fetch?: RequestInit }} [options] `fetch` is used for every request to a URL.
   * @returns {Promise<Model>}
   */
  async open(source, options = {}) {
    const isFile = source instanceof Blob || source instanceof ArrayBuffer || ArrayBuffer.isView(source) || isUrl(source)
    let pointer
    if (isFile) {
      const file = await openFile(source, options.fetch)
      pointer = await this.#call('tfcpp_open_gtuf', 'number', ['number', 'number'], [this.#host.add(file), file.size])
    } else {
      const files = await Promise.all(
        Object.entries(source).map(async ([name, value]) => [name, await openFile(value, options.fetch)]),
      )
      const list = files.map(([name, file]) => [name, this.#host.add(file), file.size])
      pointer = await this.#call('tfcpp_open_files', 'number', ['string'], [JSON.stringify(list)])
    }
    const files = JSON.parse(await this.#call('tfcpp_list', 'string', ['number'], [pointer]))
    return {
      files,
      text: (name) => this.#call('tfcpp_text', 'string', ['number', 'string'], [pointer, name]),
      json: async (name) =>
        JSON.parse(await this.#call('tfcpp_text', 'string', ['number', 'string'], [pointer, name])),
      load: (file, sessionOptions) => this.#load(pointer, file, sessionOptions),
      chatText: (chat) => this.#call('tfcpp_chat_text', 'string', ['number', 'string'], [pointer, JSON.stringify(chat)]),
      pipeline: (task, options) => this.#pipeline(pointer, files, task, options),
      close: () => this.#free('_tfcpp_close', pointer),
      [POINTER]: pointer,
    }
  }

  async #pipeline(model, files, task, { providers = [], config = {}, parts = {}, ...rest } = {}) {
    if (!this.#module._tfcpp_pipeline) throw new Error('this build has no pipelines (TFCPP_PIPELINES)')
    // By what the page and the model both have; C++ explains it when there is nothing.
    const usable = [this.#host.ort && '.onnx', this.#host.litert && '.tflite'].filter(Boolean)
    const extension = usable.find((e) => files.some(({ name }) => name.endsWith(e))) ?? usable[0]
    const pointers = Object.fromEntries(Object.entries(parts).map(([name, part]) => [name, part[POINTER]]))
    const options = { ...rest, extension, providers: allProviders(providers), config, parts: pointers }
    const pointer = await this.#call('tfcpp_pipeline', 'number', ['number', 'string', 'string'], [model, task, JSON.stringify(options)])
    const run = async (input, options = {}) => {
      const batch = Array.isArray(input) && !isChat(input)
      const held = [] // what C++ did not take because of an error
      const hold = (object) => {
        held.push(this.#host.add(object))
        return held.at(-1)
      }
      const replace = (value) => {
        if (value === null || typeof value !== 'object') return value
        if (ArrayBuffer.isView(value)) return { $data: hold(dataFile(value)), size: value.byteLength }
        if (Array.isArray(value)) return value.map(replace)
        // The size of ImageData is not a property of its own.
        const { data, width, height } = value
        if (ArrayBuffer.isView(data) && width !== undefined) return { width, height, data: replace(data) }
        return Object.fromEntries(Object.entries(value).map(([key, v]) => [key, replace(v)]))
      }
      const { on_text, ...others } = options
      let failed // an error of the page must not go through C++
      const guarded = (text, i) => {
        try {
          return on_text(text, i)
        } catch (error) {
          failed = { error }
          return false
        }
      }
      try {
        const given = JSON.stringify({ ...replace(others), ...(on_text && { on_text: hold(guarded) }) })
        const reply = await this.#call('tfcpp_pipeline_run', 'string', ['number', 'string', 'string'], [pointer, JSON.stringify(replace(batch ? input : [input])), given])
        const results = JSON.parse(reply, (_, value) => {
          if (value?.$tensor !== undefined) return this.#host.take(value.$tensor)
          return value?.$data !== undefined ? this.#host.take(value.$data).data : value
        })
        if (failed) throw failed.error
        return batch ? results : results[0]
      } finally {
        held.forEach((id) => this.#host.take(id))
      }
    }
    return Object.assign(run, {
      stream: (sampling_rate, options) => this.#stream(pointer, sampling_rate, options),
      release: () => this.#free('_tfcpp_pipeline_release', pointer),
    })
  }

  async #stream(pipeline, sampling_rate, options = {}) {
    const pointer = await this.#call('tfcpp_stream', 'number', ['number', 'number', 'string'], [pipeline, sampling_rate, JSON.stringify(options)])
    const push = async (samples) => {
      const given = samples && { $data: this.#host.add(dataFile(samples)), size: samples.byteLength }
      const reply = await this.#call('tfcpp_stream_push', 'string', ['number', 'string'], [pointer, JSON.stringify(given)])
      return JSON.parse(reply, (_, value) => (value?.$data !== undefined ? this.#host.take(value.$data).data : value))
    }
    const set = (text) => this.#call('tfcpp_stream_set', 'number', ['number', 'string'], [pointer, text]).then(() => {})
    return {
      push,
      finish: () => push(null),
      setOptions: (changed) => set(JSON.stringify(changed)),
      reset: () => set(''),
      release: () => this.#free('_tfcpp_stream_release', pointer),
    }
  }

  async #load(model, file, { providers = [], config = {}, output_location = 'cpu' } = {}) {
    const options = {
      providers: allProviders(providers),
      config,
      output_location,
    }
    const pointer = await this.#call(
      'tfcpp_load',
      'number',
      ['number', 'string', 'string'],
      [model, file, JSON.stringify(options)],
    )
    const { inputs, outputs } = JSON.parse(await this.#call('tfcpp_describe', 'string', ['number'], [pointer]))
    return {
      inputs,
      outputs,
      run: async (feeds) => {
        const list = Object.entries(feeds).map(([name, t]) => [name, this.#host.add(t), DTYPE_IDS[t.type] ?? 0, Array.from(t.dims)])
        const reply = await this.#call('tfcpp_run', 'string', ['number', 'string'], [pointer, JSON.stringify(list)])
        return Object.fromEntries(JSON.parse(reply).map(([name, id]) => [name, this.#host.take(id)]))
      },
      release: () => this.#free('_tfcpp_release', pointer),
    }
  }

  /** The number of files and tensors that C++ holds; for tests. @internal */
  get heldObjects() {
    return this.#host.objects.size
  }
}

/**
 * The runtimes of the page: one of `ort` and `litert`, or both.
 * @typedef {object} RuntimeOptions
 * @property {object} [ort] The onnxruntime-web module of the page, or onnxruntime-node in Node.js, for .onnx files.
 * @property {object} [litert] The @litertjs/core module of the page, after its loadLiteRt(), for .tflite files. Its sessions take
 *   and return tensors as { type, data, dims }.
 * @property {'jspi' | 'asyncify'} [build] Which build to load; by default the best one that works here.
 * @property {(file: string) => string} [locateFile] Where the .wasm file is.
 */

/**
 * Loads the library.
 * @param {RuntimeOptions} options
 * @returns {Promise<Runtime>}
 */
export async function createRuntime({ ort, litert, build = 'Suspending' in WebAssembly ? 'jspi' : 'asyncify', locateFile }) {
  const { default: createModule } = build === 'jspi' ? await import('./tfcpp.jspi.mjs') : await import('./tfcpp.asyncify.mjs')
  if (!ort && !litert) throw new TypeError('createRuntime() needs a runtime: { ort } or { litert }')
  const host = new Host({ ort, litert })
  const module = await createModule({ tfcpp: host, ...(locateFile && { locateFile }) })
  return new Runtime(module, host)
}
