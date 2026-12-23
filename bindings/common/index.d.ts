/** Bytes, or { data, width, height } for an image and { data, sampling_rate } for an audio. */
export interface FileInput {
  /** A path: JPEG or PNG, or WAV, MP3 or FLAC. Not on the Web. */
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
  config?: Record<string, string>
  intra_op_threads?: number
  /**
   * A directory for what a GTUF file has for an accelerator such as the Qualcomm NPU, which must be in files of its own. It is
   * written there once and never deleted. Without it, loading such a model takes much more memory. Not on the Web.
   */
  context_dir?: string
}

export interface RunOptions {
  /** Gets text as it is made; false ends it. */
  on_text?: (text: string, input: number) => boolean | void
  /** Ends the run early, whatever it does. Tasks that make text return what they have until then; others reject with the reason. Not on the Web. */
  signal?: AbortSignal
  /** Those of transformers, such as top_k and max_new_tokens */
  [option: string]: unknown
}

export interface SpeechEvent {
  type: 'start' | 'speech' | 'end'
  probability: number
  samples: Float32Array
  segment: { start: number; end: number }
}

export interface SpeechStream {
  push(samples: Float32Array): Promise<{ events: SpeechEvent[]; speaking: boolean; time: number; probability: number }>
  finish(): Promise<{ events: SpeechEvent[]; speaking: boolean; time: number; probability: number }>
  setOptions(options: object): Promise<void>
  reset(): Promise<void>
  release(): Promise<void>
}

export interface Pipeline {
  /** An array of inputs gives an array of outputs. A chat is an array of messages, or { messages, tools, ... }. */
  (input: any, options?: RunOptions): Promise<any>
  /** Only for voice activity detection */
  stream(sampling_rate: number, options?: object): Promise<SpeechStream>
  release(): Promise<void>
}

export interface Model {
  files: { name: string; size: number }[]
  text(name: string): Promise<string>
  json(name: string): Promise<any>
  /** The text that the model gets for a chat, by its template */
  chatText(chat: object[] | object): Promise<string>
  pipeline(task: string, options?: PipelineOptions): Promise<Pipeline>
  close(): Promise<void>
}

export interface Runtime {
  version?: string
  /** Loads a library with an execution provider, by the name that it uses, such as "QNNExecutionProvider". Not on the Web. */
  registerProvider?(name: string, library: string): void
  /** A GTUF file or a repo directory; on the Web also a URL, a Blob, or the files of a repo by name. */
  open(source: any): Promise<Model>
}

/**
 * Node.js and React Native: `runtime` is "ort" (the default) or "litert", and `library` the path of it. Without a path, Node.js takes
 * that of onnxruntime-node, and React Native that of the app. On the Web: `{ ort }` or `{ litert }`, the module of the page.
 */
export function createRuntime(options?: { runtime?: 'ort' | 'litert'; library?: string; [option: string]: unknown }): Promise<Runtime>
