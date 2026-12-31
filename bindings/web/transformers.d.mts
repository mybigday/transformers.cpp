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
import type { Cache, ChatInput, Message, PipelineOf, StaticCacheOptions, Task } from '../common/tasks.js'

export type * from '../common/tasks.js'

/** Where a file is */
export type Source = Blob | BufferSource | string | URL

/** How a graph runs */
export interface SessionOptions {
  /** Execution providers of the runtime, in order of preference */
  providers?: (string | object)[]
  /** Passed to the runtime as it is */
  config?: object
}

/** How a graph is loaded */
export interface GraphOptions extends SessionOptions {
  /**
   * Where onnxruntime-web leaves the outputs of a graph: `'cpu'` by default, `'gpu-buffer'` with WebGPU, or `'ml-tensor'` with WebNN.
   * The page has to call `dispose()` of each tensor that is not on the CPU. Inputs can be there too: `ort.Tensor.fromGpuBuffer()` and
   * `fromMLTensor()`. Pipelines keep on the device what the next run needs, such as key/value caches, without this.
   */
  output_location?: 'cpu' | 'gpu-buffer' | 'ml-tensor'
}

/** How a pipeline is loaded */
export interface PipelineOptions extends SessionOptions {
  /** Which files to use, such as `'q8'` */
  dtype?: string
  /** Of the graphs; `'onnx'` by default */
  subfolder?: string
  /** The dtype of single graphs, by file name without the suffix */
  graph_dtypes?: Record<string, string>
  /** Of LiteRT.js on the CPU. onnxruntime-web has `ort.env.wasm.numThreads` */
  intra_op_threads?: number
  /** Other opened models that this one needs */
  parts?: Record<string, Model>
}

/**
 * Runs a task: `await run(input, options)`. An array of inputs gives an array of outputs. A chat is an array of messages.
 * Options have the names of transformers, such as `top_k` and `max_new_tokens`. {@link Tasks} has those of each task.
 *
 * Call `release()` when it is not needed any more. Without the name of its task, the type takes and returns anything.
 */
export type Pipeline<T extends Task = any> = PipelineOf<T>

/** An input or output of a graph. Dimensions that are not fixed are -1. */
export interface ValueInfo {
  name: string
  type: string
  shape: number[]
}

/** A tensor of the runtime: `ort.Tensor`, or `{ type, data, dims }` for LiteRT.js */
export interface RuntimeTensor {
  readonly type: string
  readonly data: any
  readonly dims: readonly number[]
  dispose?(): void
}

/** A graph that is loaded */
export interface Session {
  inputs: ValueInfo[]
  outputs: ValueInfo[]
  /** Takes and returns tensors by name */
  run(feeds: Record<string, RuntimeTensor>): Promise<Record<string, RuntimeTensor>>
  /** Frees it */
  release(): Promise<void>
}

/** A model that is open */
export interface Model {
  files: { name: string; size: number }[]
  /** Reads a file as text */
  text(name: string): Promise<string>
  /** Reads a file as JSON */
  json(name: string): Promise<any>
  /** Loads one graph */
  load(file: string, options?: GraphOptions): Promise<Session>
  /** Makes a function that runs a task */
  pipeline<T extends Task>(task: T, options?: PipelineOptions): Promise<Pipeline<T>>
  /** The text that the model gets for a chat, by its template */
  chatText(chat: Message[] | ChatInput): Promise<string>
  /** Frees it, except for what pipelines and sessions still need */
  close(): Promise<void>
}

/** The library with the runtimes of the page, from {@link createRuntime} */
export interface Runtime {
  /**
   * Opens a model: a GTUF file, or the files of a repo by name.
   * @param options `fetch` is used for every request to a URL.
   */
  open(source: Source | Record<string, Source>, options?: { fetch?: RequestInit }): Promise<Model>
}

/** The runtimes of the page: one of `ort` and `litert`, or both */
export interface RuntimeOptions {
  /** The onnxruntime-web module of the page, or onnxruntime-node in Node.js, for .onnx files */
  ort?: object
  /** The module of LiteRT.js of the page, after its loadLiteRt(), for .tflite files. Its sessions take and return tensors as { type, data, dims }. */
  litert?: object
  /** Which build to load; by default the best one that works here */
  build?: 'jspi' | 'asyncify'
  /** Where the .wasm file is */
  locateFile?: (file: string) => string
}

declare class BaseCache implements Cache {
  readonly implementation: 'auto' | 'dynamic' | 'static'
  readonly length: number
  readonly reused: number
  save(): Promise<Uint8Array>
  clear(): Promise<void>
  release(): Promise<void>
}

/** The kind of cache that fits the model. It works with every one. */
export class AutoCache extends BaseCache {
  constructor()
  /** One that was saved, of any kind. The first call with it rejects when it is of another model. */
  static load(file: Uint8Array): Promise<AutoCache>
}
/** Grows with the text. Not for graphs that have the length in them. */
export class DynamicCache extends BaseCache {
  constructor()
  static load(file: Uint8Array): Promise<DynamicCache>
}
/**
 * Has all its memory from the start, and ends the text when that is full. For graphs that have the length in them, such as those for NPUs,
 * and for those that write to memory of any length.
 */
export class StaticCache extends BaseCache {
  constructor(options?: StaticCacheOptions)
  static load(file: Uint8Array, options?: StaticCacheOptions): Promise<StaticCache>
}

/** Loads the library. */
export function createRuntime(options: RuntimeOptions): Promise<Runtime>
