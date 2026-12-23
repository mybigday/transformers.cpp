const { NativeModules } = require('react-native')
const { makeRuntime } = require('../common/native.js')

let native

// The functions of ../node/addon.cpp: those that take long get done(error, result) here instead of returning a promise.
const load = () => {
  if (!NativeModules.TransformersCpp) throw new Error('@fugood/transformers.cpp is not linked: build the app again')
  const error = NativeModules.TransformersCpp.install()
  if (error) throw new Error(`@fugood/transformers.cpp: ${error}`)
  const module = global.__transformersCpp
  const promised = (start) =>
    new Promise((resolve, reject) => {
      start((failure, result) => (failure === null ? resolve(result) : reject(new Error(failure))))
    })
  const later = (name) => (...args) => promised((done) => module[name](...args, done))
  const functions = {}
  for (const name of ['openRuntime', 'runtimeVersion', 'registerProvider', 'modelFiles', 'modelText', 'openStream', 'setStream', 'releaseModel', 'releasePipeline', 'releaseStream']) functions[name] = module[name]
  return {
    ...functions,
    openModel: later('openModel'),
    chatText: later('chatText'),
    makePipeline: later('makePipeline'),
    pushStream: later('pushStream'),
    run(...args) {
      let stop
      const promise = promised((done) => {
        stop = module.run(...args, done)
      })
      return { promise, stop: () => stop() }
    },
  }
}

/** @see ../common/index.d.ts */
exports.createRuntime = async ({ runtime = 'ort', library = '' } = {}) => {
  native ??= load()
  return makeRuntime(native, native.openRuntime(runtime, library))
}
