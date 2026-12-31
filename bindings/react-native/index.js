const { NativeModules } = require('react-native')
const { makeCaches, makeRuntime } = require('../common/native.js')

let native

// The functions of ../node/addon.cpp: those that take long get done(error, result) here instead of returning a promise.
const load = () => {
  if (!NativeModules.TransformersCpp) throw new Error('transformers.rn is not linked: build the app again')
  const error = NativeModules.TransformersCpp.install()
  if (error) throw new Error(`transformers.rn: ${error}`)
  const module = global.__transformersCpp
  const promised = (start) =>
    new Promise((resolve, reject) => {
      start((failure, result) => (failure === null ? resolve(result) : reject(new Error(failure))))
    })
  const later = (name) => (...args) => promised((done) => module[name](...args, done))
  const functions = {}
  for (const name of ['openRuntime', 'runtimeVersion', 'registerProvider', 'modelFiles', 'modelText', 'openStream', 'setStream', 'releaseModel', 'releasePipeline', 'releaseStream', 'newCache', 'cacheInfo', 'clearCache', 'releaseCache']) functions[name] = module[name]
  return {
    ...functions,
    openModel: later('openModel'),
    chatText: later('chatText'),
    makePipeline: later('makePipeline'),
    pushStream: later('pushStream'),
    loadCache: later('loadCache'),
    saveCache: later('saveCache'),
    run(...args) {
      let stop
      const promise = promised((done) => {
        stop = module.run(...args, done)
      })
      return { promise, stop: () => stop() }
    },
  }
}

const functions = () => (native ??= load())

const caches = makeCaches(functions)
exports.AutoCache = caches.AutoCache
exports.DynamicCache = caches.DynamicCache
exports.StaticCache = caches.StaticCache

/** @see ../common/index.d.ts */
exports.createRuntime = async ({ runtime = 'ort', library = '' } = {}) => {
  return makeRuntime(functions(), functions().openRuntime(runtime, library))
}
