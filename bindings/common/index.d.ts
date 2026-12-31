// The types of the packages for Node.js and React Native
import type { Cache, ChatInput, Message, PipelineOf, StaticCacheOptions, Task } from './tasks.js'

export type * from './tasks.js'

/** An image as JPEG or PNG, or an audio as WAV, MP3 or FLAC */
export interface FileInput {
  $file: string
  /** Of an audio, when the model does not say what it wants */
  sampling_rate?: number
}

export interface Provider {
  name: string
  options?: Record<string, string>
}

export interface PipelineOptions {
  /** Which files to use, such as "q8" */
  dtype?: string
  /** Of the graphs; "onnx" by default */
  subfolder?: string
  /** The dtype of single graphs, by file name without the suffix */
  graph_dtypes?: Record<string, string>
  /** Other models that this one needs, opened or as a path */
  parts?: Record<string, Model | string>
  /** Execution providers of the runtime, in order of preference */
  providers?: (string | Provider)[]
  /** Passed to the runtime as it is */
  config?: Record<string, string>
  intra_op_threads?: number
  /** 0 is a little more exact than the default, 4, for weights of 4 or 8 bits, but slower on ARM */
  accuracy_level?: number
  /** In tokens, for files of LiteRT that leave it open */
  cache_length?: number
  /**
   * A directory for what a GTUF file has for an accelerator such as the Qualcomm NPU, which must be in files of its own. It is
   * written there once and never deleted. Without it, loading such a model takes much more memory.
   */
  context_dir?: string
}

/** Options that all tasks have */
export interface RunOptions {
  /** Ends the run early, whatever it does. Tasks that make text return what they have until then; others reject with the reason. */
  signal?: AbortSignal
}

export interface SpeakerOptions extends RunOptions {
  /** Also writes the speaker into this file. `{ $file: path }` is then the option `speaker` for it. */
  path?: string
}

/** Without the name of its task, it takes and returns anything. */
export type Pipeline<T extends Task = any> = PipelineOf<T, FileInput, RunOptions, SpeakerOptions>

export interface Model {
  path: string
  files: { name: string; size: number }[]
  /** Reads a file as text */
  text(name: string): Promise<string>
  /** Reads a file as JSON */
  json(name: string): Promise<any>
  /** The text that the model gets for a chat, by its template */
  chatText(chat: Message[] | ChatInput): Promise<string>
  /** Makes a function that runs a task */
  pipeline<T extends Task>(task: T, options?: PipelineOptions): Promise<Pipeline<T>>
  /** Frees it, except for what pipelines still need */
  close(): Promise<void>
}

export interface Runtime {
  version: string
  /** Loads a library with an execution provider, by the name that it uses, such as "QNNExecutionProvider". */
  registerProvider(name: string, library: string): void
  /** A GTUF file, or the directory of a repo */
  open(path: string): Promise<Model>
}

export interface RuntimeOptions {
  /** ONNX Runtime by default */
  runtime?: 'ort' | 'litert'
  /** The path of the runtime. Without it, Node.js takes that of onnxruntime-node, and React Native that of the app. */
  library?: string
}

declare class FileCache implements Cache {
  readonly implementation: 'auto' | 'dynamic' | 'static'
  readonly length: number
  readonly reused: number
  save(): Promise<Uint8Array>
  /** Writes it to a file instead, without a copy in memory */
  save(options: { path: string }): Promise<void>
  clear(): Promise<void>
  release(): Promise<void>
}

/** The kind of cache that fits the model. It works with every one. */
export class AutoCache extends FileCache {
  constructor()
  /** One that was saved, of any kind. The first call with it rejects when it is of another model. */
  static load(file: Uint8Array | { $file: string }): Promise<AutoCache>
}
/** Grows with the text. Not for graphs that have the length in them. */
export class DynamicCache extends FileCache {
  constructor()
  static load(file: Uint8Array | { $file: string }): Promise<DynamicCache>
}
/**
 * Has all its memory from the start, and ends the text when that is full. For graphs that have the length in them, such as those for NPUs,
 * and for those that write to memory of any length.
 */
export class StaticCache extends FileCache {
  constructor(options?: StaticCacheOptions)
  static load(file: Uint8Array | { $file: string }, options?: StaticCacheOptions): Promise<StaticCache>
}

export function createRuntime(options?: RuntimeOptions): Promise<Runtime>
