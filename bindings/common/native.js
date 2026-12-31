// What the bindings for Node.js and React Native have in common: the interface of bindings/web/transformers.mjs, on the functions of
// a native module (../node/addon.cpp, ../react-native/cpp).

const isChat = (input) => Array.isArray(input) && input.length > 0 && input[0]?.role !== undefined
const allProviders = (providers) => providers.map((p) => (typeof p === 'string' ? { name: p } : p))

// By the names that transformers.cpp has for types
const ARRAYS = {
  float32: Float32Array,
  float64: Float64Array,
  int8: Int8Array,
  uint8: Uint8Array,
  bool: Uint8Array,
  int16: Int16Array,
  uint16: Uint16Array,
  float16: Uint16Array, // the bits, as not every engine has Float16Array
  int32: Int32Array,
  uint32: Uint32Array,
  int64: globalThis.BigInt64Array,
  uint64: globalThis.BigUint64Array,
}

// Takes typed arrays out of a value that becomes JSON.
const pack = (value, data) => {
  if (value === null || typeof value !== 'object') return value
  if (ArrayBuffer.isView(value)) return { $data: data.push(value) - 1, size: value.byteLength }
  if (Array.isArray(value)) return value.map((v) => pack(v, data))
  const out = {}
  for (const key of Object.keys(value)) out[key] = pack(value[key], data)
  // Those of ImageData are not properties of its own.
  if (ArrayBuffer.isView(value.data) && value.width !== undefined) Object.assign(out, { data: pack(value.data, data), width: value.width, height: value.height })
  return out
}

const unpack = ({ text, data }) =>
  JSON.parse(text, (_, value) => {
    const at = value?.$data ?? value?.$tensor
    if (at === undefined) return value
    const array = new ARRAYS[value.type](data[at])
    return value.$tensor === undefined ? array : { type: value.type, data: array, dims: value.dims }
  })

const once = (release) => {
  let released = false
  return async () => {
    if (!released) release()
    released = true
  }
}

// One call after another: they could overtake each other on the threads of the native module, and those that wait would keep threads.
const inOrder = () => {
  let last = Promise.resolve()
  return (work) => {
    const result = last.then(work)
    last = result.catch(() => {})
    return result
  }
}

function makeStream(native, handle) {
  const next = inOrder()
  const push = (samples) => next(async () => unpack(await native.pushStream(handle, samples)))
  return {
    push,
    finish: () => push(null),
    setOptions: (options) => next(() => native.setStream(handle, JSON.stringify(options))),
    reset: () => next(() => native.setStream(handle, null)),
    release: () => next(() => native.releaseStream(handle)),
  }
}

// The signals of React Native have neither a reason nor throwIfAborted().
const reasonOf = (signal) => signal.reason ?? Object.assign(new Error('The operation was aborted'), { name: 'AbortError' })

// ---- caches

const states = new WeakMap() // of a cache: its handle, and the calls that have it

const stateOf = (cache) => {
  const state = states.get(cache)
  if (!state) throw new TypeError('the option cache must be an AutoCache, a DynamicCache or a StaticCache')
  if (state.released) throw new Error('the cache is released already')
  return state
}

/** The classes of ../common/index.d.ts. `load` returns the functions of the native module. */
exports.makeCaches = (load) => {
  const info = (cache) => JSON.parse(load().cacheInfo(stateOf(cache).handle))
  const hold = (cache, handle) => states.set(cache, { handle, calls: new Set() })
  const given = (implementation, { max_cache_len } = {}) => JSON.stringify({ implementation, max_cache_len })

  class Cache {
    constructor(implementation, options) {
      hold(this, load().newCache(given(implementation, options)))
    }
    get implementation() {
      return info(this).implementation
    }
    get length() {
      return info(this).length
    }
    get reused() {
      return info(this).reused
    }
    async save({ path } = {}) {
      const { data } = await load().saveCache(stateOf(this).handle, path ?? null)
      return path === undefined ? new Uint8Array(data[0]) : undefined
    }
    async clear() {
      load().clearCache(stateOf(this).handle)
    }
    // After the calls that have it, also those that wait
    async release() {
      const state = states.get(this)
      if (state.released) return
      state.released = true
      await Promise.allSettled(state.calls)
      load().releaseCache(state.handle)
    }
  }
  const open = async (type, implementation, file, options) => {
    const from = ArrayBuffer.isView(file) ? file : file?.$file
    if (from === undefined) throw new TypeError('a cache is loaded from the bytes or the { $file } of one that was saved')
    const cache = Object.create(type.prototype)
    hold(cache, await load().loadCache(given(implementation, options), from))
    return cache
  }
  class AutoCache extends Cache {
    constructor() {
      super('auto')
    }
    static load(file) {
      return open(AutoCache, 'auto', file)
    }
  }
  class DynamicCache extends Cache {
    constructor() {
      super('dynamic')
    }
    static load(file) {
      return open(DynamicCache, 'dynamic', file)
    }
  }
  class StaticCache extends Cache {
    constructor(options) {
      super('static', options)
    }
    static load(file, options) {
      return open(StaticCache, 'static', file, options)
    }
  }
  return { AutoCache, DynamicCache, StaticCache }
}

function makePipeline(native, handle) {
  const next = inOrder()
  const run = async (input, { on_text, signal, ...options }, cache) => {
    if (signal?.aborted) throw reasonOf(signal)
    const batch = Array.isArray(input) && !isChat(input)
    const data = []
    let failed // an error of the application must not get lost
    let stop
    const guarded = (text, i) => {
      if (failed) return
      try {
        if (on_text(text, i) === false) stop()
      } catch (error) {
        failed = { error }
        stop()
      }
    }
    const given = JSON.stringify({ ...pack(options, data), ...(on_text && { on_text: 1 }) })
    const call = native.run(handle, JSON.stringify(pack(batch ? input : [input], data)), given, data, cache?.handle ?? null, on_text ? guarded : null)
    stop = call.stop
    signal?.addEventListener?.('abort', stop)
    try {
      const results = unpack(await call.promise)
      if (failed) throw failed.error
      return batch ? results : results[0]
    } catch (error) {
      if (failed) throw failed.error
      if (signal?.aborted) throw reasonOf(signal)
      throw error
    } finally {
      signal?.removeEventListener?.('abort', stop)
    }
  }
  const call = async (input, { cache, ...options } = {}) => {
    const state = cache == null ? undefined : stateOf(cache)
    const result = next(() => run(input, options, state))
    if (!state) return result
    state.calls.add(result)
    return result.finally(() => state.calls.delete(result))
  }
  return Object.assign(call, {
    createSpeaker: (recording, { path, signal } = {}) => call(recording, { create_speaker: true, path, signal }),
    stream: async (sampling_rate, options = {}) => makeStream(native, native.openStream(handle, sampling_rate, JSON.stringify(options))),
    release: () => next(() => native.releasePipeline(handle)),
  })
}

/**
 * @param {object} native The functions of the native module.
 * @param {object} runtime What its openRuntime() returned.
 */
exports.makeRuntime = (native, runtime) => ({
  version: native.runtimeVersion(runtime),
  registerProvider: (name, library) => native.registerProvider(runtime, name, library),
  async open(path) {
    const handle = await native.openModel(path)
    return {
      path,
      files: JSON.parse(native.modelFiles(handle)),
      text: async (name) => native.modelText(handle, name),
      json: async (name) => JSON.parse(native.modelText(handle, name)),
      chatText: async (chat) => (await native.chatText(handle, JSON.stringify(chat))).text,
      async pipeline(task, { providers = [], parts = {}, ...options } = {}) {
        const paths = {}
        for (const name of Object.keys(parts)) paths[name] = parts[name].path ?? parts[name]
        const given = JSON.stringify({ ...options, providers: allProviders(providers), parts: paths })
        return makePipeline(native, await native.makePipeline(runtime, handle, task, given))
      },
      close: once(() => native.releaseModel(handle)),
    }
  },
})
