// What each task takes and returns, for all bindings for JavaScript: ./pipelines.cpp in types. `File` is what a binding takes as the
// name of a file, and never on the Web.

// ---- what tasks take

/** An image: 1, 3 or 4 bytes for each pixel. ImageData of a page is one. */
export interface RawImage {
  data: Uint8Array | Uint8ClampedArray
  width: number
  height: number
}

/** Mono, from -1 to 1 */
export interface RawAudio {
  data: Float32Array
  sampling_rate: number
}

/** A text, or a pair of them, as rerankers take it */
export type TextInput = string | { text: string; text_pair?: string }

/** Text, or what stands for an image or audio, such as `{ type: 'image' }` */
export interface ContentPart {
  type: string
  text?: string
  [key: string]: any
}

export interface ToolCall {
  type?: string
  id?: string
  function: { name: string; arguments: any }
}

/** With what else the chat template of the model reads */
export interface Message {
  role: string
  content?: string | ContentPart[] | null
  reasoning_content?: string
  tool_calls?: ToolCall[]
  [key: string]: any
}

export interface ChatInput {
  messages: Message[]
  /** Functions that the model can call, as JSON schemas */
  tools?: object[]
  documents?: object[]
  /** Others that the template of the model reads, such as `{ enable_thinking: false }` */
  variables?: Record<string, unknown>
  /** Instead of that of the model */
  chat_template?: string
  /** Lets the model answer. False by default */
  add_generation_prompt?: boolean
  /** Lets the model go on with the last message */
  continue_final_message?: boolean
}

/** A text to go on with, or a chat */
export type Prompt = string | { text: string } | Message[] | ChatInput

/** In the order of the prompt */
export interface PromptFiles<File = never> {
  images?: (RawImage | File)[]
  audios?: (RawAudio | File)[]
}

export type MultimodalPrompt<File = never> = string | Message[] | (({ text: string } | ChatInput) & PromptFiles<File>)

export type DecisionQuestion = { instructions: unknown } & (
  | { type: 'choice'; criteria: Record<string, string | null> }
  /** From the lowest level on */
  | { type: 'score'; criteria: string[] }
  | { type: 'noul'; criteria?: { true?: string | null; false?: string | null; yes?: string | null; no?: string | null } | null }
)

export interface DecisionInput {
  /** What the questions are about: a text, or any other value */
  state: unknown
  questions: Record<string, DecisionQuestion>
}

// ---- options

/** Those of GenerationConfig in transformers. What is not set comes from generation_config.json of the model. */
export interface GenerationOptions {
  max_new_tokens?: number
  /** With the prompt */
  max_length?: number
  min_new_tokens?: number
  min_length?: number
  num_beams?: number
  length_penalty?: number
  early_stopping?: boolean | 'never'
  renormalize_logits?: boolean
  do_sample?: boolean
  temperature?: number
  top_k?: number
  top_p?: number
  min_p?: number
  typical_p?: number
  epsilon_cutoff?: number
  eta_cutoff?: number
  /** A whole number. The same one gives the same result; without it, each call has another. */
  seed?: number
  sequence_bias?: [number[], number][]
  repetition_penalty?: number
  no_repeat_ngram_size?: number
  bad_words_ids?: number[][]
  forced_bos_token_id?: number
  forced_eos_token_id?: number | number[]
  exponential_decay_length_penalty?: [number, number]
  suppress_tokens?: number[]
  begin_suppress_tokens?: number[]
  eos_token_id?: number | number[]
}

export interface TextOptions {
  /** Gets text as it is made, and the index of its input; false ends it. */
  on_text?: (text: string, input: number) => boolean | void
}

/**
 * What a model has computed for a text. A later call whose text begins in the same way, such as the next turn of a chat, computes only what
 * is new. It is of the class AutoCache, DynamicCache or StaticCache; the graph of the model decides which ones work. Calls at the same time
 * cannot share one. Call `release()` when it is not needed any more.
 */
export interface Cache {
  /** `'auto'` is an AutoCache before its first use */
  readonly implementation: 'auto' | 'dynamic' | 'static'
  /** In tokens, after the last call */
  readonly length: number
  /** How many tokens of the last prompt it had already */
  readonly reused: number
  /**
   * The cache as a file, for a later run of the program. It is large, has the text in it, and is for this model only, in the same dtype.
   * Rejects for prompts with images or audio.
   */
  save(): Promise<Uint8Array>
  /** Frees the memory. It can be used again. */
  clear(): Promise<void>
  /** Frees it, after the calls that have it */
  release(): Promise<void>
}

export interface StaticCacheOptions {
  /** In tokens. Models that have the length in their graph do not need it; with less, a text ends earlier. */
  max_cache_len?: number
}

export interface TextGenerationOptions extends GenerationOptions, TextOptions {
  /** Each one ends the text, and is not part of it. */
  stop_strings?: string[]
  /** How to read the message, as JSON; else as the model says */
  response_template?: string
  /** Keeps what is computed for the next call, which computes only what is new: an AutoCache, for example. For one input at a time */
  cache?: Cache
}

export interface ZeroShotOptions {
  candidate_labels: string[]
  /** With `{}` in the place of the label */
  hypothesis_template?: string
}

export interface SpeechRecognitionOptions extends GenerationOptions, TextOptions {
  /** Such as "en" or "english", for models that have a choice; else the model finds out */
  language?: string
  task?: 'transcribe' | 'translate'
  /** True is the same as "segment" */
  return_timestamps?: boolean | 'segment' | 'word'
  /** Names and other words that are likely, written as they should be. Not for CTC models */
  hotwords?: string[]
  /** How much more likely each of their tokens is, as a logarithm; 1.5 */
  hotwords_score?: number
  chunk_length_s?: number
  stride_length_s?: number
}

/** All but the threshold are in seconds. */
export interface VoiceActivityOptions {
  threshold?: number
  min_speech_duration?: number
  min_silence_duration?: number
  max_speech_duration?: number
  speech_pad?: number
}

/** The voice, in the way that the model wants it. Models with one voice, and those for music, need none. */
export interface TextToAudioOptions<File = never, SpeakerFile = never> extends GenerationOptions {
  /** One that comes with the model, by the name of its file in `voices/`, such as "af_heart" for Kokoro */
  voice?: string
  /** The numbers of a voice file that comes with the model */
  speaker_embeddings?: Float32Array
  /** A few seconds of a recording */
  speaker_audio?: RawAudio | File
  /** What createSpeaker() returned, so that the model need not listen to the recording again; or a speaker of OuteTTS */
  speaker?: Uint8Array | SpeakerFile | OuteTTSSpeaker
  /** For models that read phonemes: those of each text that the model asks for */
  phonemes?: Record<string, string>
  exaggeration?: number
  speed?: number
  num_inference_steps?: number
  guidance_scale?: number
}

/** As the outetts library writes it */
export interface OuteTTSSpeaker {
  text: string
  words: object[]
  [key: string]: any
}

// ---- what tasks return

export interface Tensor {
  type: string
  data: Float32Array
  dims: readonly number[]
}

export interface ImageOutput extends RawImage {
  data: Uint8Array
  /** 1, 3 or 4 */
  channels: number
}

export interface Label {
  label: string
  score: number
}

/** In pixels of the image, from its top left */
export interface Box {
  xmin: number
  ymin: number
  xmax: number
  ymax: number
}

export interface Detection extends Label {
  box: Box
}

export interface Entity extends Label {
  word: string
  /** In the text, in bytes of UTF-8 */
  start: number
  end: number
}

export interface Answer {
  answer: string
  score: number
  /** In the context, in bytes of UTF-8 */
  start: number
  end: number
}

export interface FillMaskCandidate {
  token: number
  token_str: string
  score: number
  /** All of the text, with this token */
  sequence: string
}

export type FinishReason = 'stop' | 'length' | 'cancelled'

export interface TextGenerationOutput {
  /** That is new */
  text: string
  ids: number[]
  prompt_tokens: number
  finish_reason: FinishReason
  /** For chats: to be added to the messages */
  message?: Message
  /** Why a part of the text is not in the message, such as a call that is cut off */
  message_error?: string
}

export interface ImageTextToTextOutput extends TextGenerationOutput {
  /** For models that name places, such as Florence-2. x and y in pixels: 2 for a box, else those of a polygon */
  regions?: { label: string; corners: [number, number][] }[]
}

export interface AnyToAnyOutput extends ImageTextToTextOutput {
  images?: ImageOutput[]
  audio?: RawAudio
}

export interface TextOutput {
  text: string
}

export interface SpeechRecognitionOutput {
  text: string
  finish_reason: FinishReason
  /** A code, from models that know it */
  language?: string
  /** With return_timestamps. In seconds */
  chunks?: { text: string; timestamp: [number, number] }[]
}

/** In seconds */
export interface SpeechSegment {
  start: number
  end: number
}

export interface VoiceActivityOutput {
  segments: SpeechSegment[]
  /** Of each frame */
  probabilities: Float32Array
  /** In seconds */
  frame_length: number
}

export interface ImageSegment {
  /** Empty when the model only tells the foreground from the background */
  label: string
  /** Null for what is not an object */
  score: number | null
  /** Grey, of the size of the image: 255 where the segment is */
  mask: ImageOutput
}

export interface DepthOutput {
  /** [height, width] of the image, in the unit of the model */
  predicted_depth: Tensor
  /** The same in grey */
  depth: ImageOutput
}

export type DecisionAnswer =
  | { type: 'choice'; choice: string; probabilities: Record<string, number>; confidence: number }
  | { type: 'score'; score: number; legend: Record<string, string>; probabilities: Record<string, number>; confidence: number }
  /** The probability of yes */
  | { type: 'noul'; noul: number }

export interface DecisionOutput {
  answers: Record<string, DecisionAnswer>
  usage: { input_tokens: number; output_tokens: number }
}

// ---- the tasks

interface Of<Input, Options, Output> {
  input: Input
  options: Options
  output: Output
}

/** The input, options and output of each task, by its name */
export interface Tasks<File = never> {
  'text-generation': Of<Prompt, TextGenerationOptions, TextGenerationOutput>
  'text2text-generation': Of<string, GenerationOptions & TextOptions, TextOutput>
  summarization: Of<string, GenerationOptions & TextOptions, TextOutput>
  translation: Of<string, GenerationOptions & TextOptions & { src_lang?: string; tgt_lang?: string }, TextOutput>
  'feature-extraction': Of<TextInput, { pooling?: 'none' | 'mean' | 'cls' | 'last_token'; normalize?: boolean }, Tensor>
  'fill-mask': Of<string, { top_k?: number; targets?: string[] }, FillMaskCandidate[][]>
  'question-answering': Of<
    { question: string; context: string },
    { top_k?: number; max_answer_len?: number; handle_impossible_answer?: boolean; align_to_words?: boolean; max_seq_len?: number; doc_stride?: number },
    Answer[]
  >
  'text-classification': Of<TextInput, { top_k?: number }, Label[]>
  'token-classification': Of<string, { aggregation_strategy?: 'none' | 'simple' | 'first' | 'average' | 'max'; ignore_labels?: string[]; stride?: number }, Entity[]>
  'zero-shot-classification': Of<string, ZeroShotOptions & { multi_label?: boolean }, Label[]>
  decision: Of<DecisionInput, {}, DecisionOutput>

  'automatic-speech-recognition': Of<RawAudio | File, SpeechRecognitionOptions, SpeechRecognitionOutput>
  'voice-activity-detection': Of<RawAudio | File, VoiceActivityOptions, VoiceActivityOutput>
  'text-to-audio': Of<string, TextToAudioOptions<File, [File] extends [never] ? never : { $file: string }>, RawAudio>
  'audio-classification': Of<RawAudio | File, { top_k?: number; multi_label?: boolean }, Label[]>
  'zero-shot-audio-classification': Of<RawAudio | File, ZeroShotOptions, Label[]>

  'image-classification': Of<RawImage | File, { top_k?: number }, Label[]>
  'object-detection': Of<RawImage | File, { threshold?: number }, Detection[]>
  'image-segmentation': Of<
    RawImage | File,
    { subtask?: 'semantic' | 'panoptic'; threshold?: number; mask_threshold?: number; overlap_mask_area_threshold?: number; labels_to_fuse?: string[] },
    ImageSegment[]
  >
  'depth-estimation': Of<RawImage | File, {}, DepthOutput>
  'background-removal': Of<RawImage | File, {}, ImageOutput>
  'image-to-image': Of<RawImage | File, {}, ImageOutput>
  'image-feature-extraction': Of<RawImage | File, { pool?: boolean }, Tensor>
  'zero-shot-image-classification': Of<RawImage | File, ZeroShotOptions, Label[]>
  'zero-shot-object-detection': Of<RawImage | File, { candidate_labels: string[]; threshold?: number; top_k?: number }, Detection[]>

  'image-text-to-text': Of<MultimodalPrompt<File>, TextGenerationOptions, ImageTextToTextOutput>
  'audio-text-to-text': Of<MultimodalPrompt<File>, TextGenerationOptions, ImageTextToTextOutput>
  'any-to-any': Of<MultimodalPrompt<File>, TextGenerationOptions & { generation_mode?: 'text' | 'image' | 'audio' }, AnyToAnyOutput>
  'image-to-text': Of<RawImage | File, GenerationOptions & TextOptions, TextOutput>
  'document-question-answering': Of<{ image: RawImage | File; question: string }, GenerationOptions, { answer: string }>
}

export type Task = keyof Tasks

// ---- pipelines

/** The options can only be left out where none of them is needed. */
type Given<Options> = {} extends Options ? [options?: Options] : [options: Options]

/** An array of inputs gives an array of outputs. An array of messages is one chat. */
export interface Run<Input, Options, Output> {
  (input: Input, ...options: Given<Options>): Promise<Output>
  (inputs: Input[], ...options: Given<Options>): Promise<Output[]>
}

export interface SpeechEvent {
  type: 'start' | 'speech' | 'end'
  probability: number
  /** The audio since the last event */
  samples: Float32Array
  segment: SpeechSegment
}

export interface SpeechState {
  events: SpeechEvent[]
  /** Between `start` and `end` */
  speaking: boolean
  /** How much it has looked at, in seconds */
  time: number
  /** Of the last frame */
  probability: number
}

/** Where someone speaks in audio that is still coming */
export interface SpeechStream {
  /** Parts of any length */
  push(samples: Float32Array): Promise<SpeechState>
  /** The audio is over: returns what push() does, and is ready for another audio. */
  finish(): Promise<SpeechState>
  /** From the next frame on */
  setOptions(options: VoiceActivityOptions): Promise<void>
  /** Forgets everything, for another audio */
  reset(): Promise<void>
  /** Frees it */
  release(): Promise<void>
}

interface Streams {
  /** For audio that is still coming, of this rate */
  stream(sampling_rate: number, options?: VoiceActivityOptions): Promise<SpeechStream>
}

interface Speakers<File, SpeakerOptions> {
  /**
   * What the model makes of a recording, to be used as the option `speaker` as often as wanted, also after it was saved as a file. It is
   * for this model only, in every dtype. Chatterbox can do this; others reject.
   */
  createSpeaker(recording: RawAudio | File, options?: SpeakerOptions): Promise<Uint8Array>
}

/**
 * A function that runs a task. `Shared` are options that all tasks of a binding have, and `SpeakerOptions` those of createSpeaker().
 * Only voice activity detection has stream(), and only text to audio createSpeaker(), so these are optional when the task is `any`.
 */
export type PipelineOf<T extends Task, File = never, Shared = {}, SpeakerOptions = {}> = Run<Tasks<File>[T]['input'], Tasks<File>[T]['options'] & Shared, Tasks<File>[T]['output']> & {
  /** Frees it, when nothing runs any more */
  release(): Promise<void>
} & (string extends T
    ? Partial<Streams & Speakers<File, SpeakerOptions>>
    : [T] extends ['voice-activity-detection']
      ? Streams
      : [T] extends ['text-to-audio']
        ? Speakers<File, SpeakerOptions>
        : {})
