# Speech

The library does not read audio files, and does not resample: an `Audio` has mono samples from -1 to 1.

## Speech recognition

```cpp
auto transcribe = pipeline<AutomaticSpeechRecognition>("whisper-tiny_timestamped", make_ort_backend());

AutomaticSpeechRecognition::Options o;
o.timestamps = AutomaticSpeechRecognition::Timestamps::word;
o.on_text    = [](size_t, const std::string & text) { std::cout << text << std::flush; return true; }; // false ends it
auto out = transcribe->run(Audio{ samples, 16000 }, o); // mono, -1 to 1, at the sampling rate of the model
```

| Models | Timestamps | Long audio |
|---|---|---|
| Whisper, also with fixed shapes for an NPU | segments; words if the graph outputs its cross attentions | each window begins where the last segment ended, or overlapping chunks with `chunk_length_s` |
| Moonshine | no | parts of 30 seconds |
| Cohere Transcribe, and 2 | words, and sentences made of them, with 2 only | parts of up to 35 seconds, split where it is quiet |
| Parakeet CTC, wav2vec2, wav2vec2-BERT, HuBERT, WavLM, UniSpeech, SenseVoice | words, and sentences made of them | overlapping windows |
| Parakeet TDT | the same | overlapping windows, decoded as one |
| streaming Zipformer transducer | the same | as it comes |

There is no retry at a higher temperature. `LoadOptions::graph_dtypes` gives single graphs another dtype, for example `{ { "decoder_model_merged", "q4" } }`.

## Voice activity detection

`run()` finds the speech in a whole recording. For audio that is still coming, each `stream()` has its own memory of the model, and tells when speech begins and ends, with its audio:

```cpp
auto detect = pipeline<VoiceActivityDetection>("silero-vad", make_ort_backend());
auto listen = detect->stream(16000, options); // many can run at the same time

using Type = VoiceActivityDetection::Stream::Event::Type;
for (auto & event : listen->push(pcm16, count)) { // parts of any length; finish() at the end
    if (event.type == Type::start) speech.clear();
    speech.insert(speech.end(), event.samples.begin(), event.samples.end());
    if (event.type == Type::end) transcribe_later(speech);
}
```

`set_options()` changes the thresholds while it runs, and `reset()` begins another audio.

## Text to speech and music

```cpp
auto speak = pipeline<TextToAudio>("Supertonic-TTS-ONNX", make_ort_backend());

TextToAudio::Options o;
o.speaker_embeddings = voice; // the numbers of a voice file that comes with the model
Audio audio = speak->run("Hello there.", o);
```

### Voices

A model that comes with voices has them as files in `voices/`, which a GTUF file keeps. `Voices` finds them by name:

```cpp
#include <transformers/voices.h>

const Voices voices(*open_model("Kokoro-82M-v1.0-ONNX"));
voices.choose("af_heart", o); // voices.names() has all
```

Chatterbox, Pocket TTS, Qwen3-TTS and MOSS-TTS-Nano speak like a recording: a few seconds as `speaker_audio`, with 24000 samples per second, or 48000 for MOSS-TTS-Nano (`speaker_sampling_rate()` tells). They have to listen to that first. For a voice that is used again, do this once:

```cpp
auto amy = speak->create_speaker(recording); // keep as many of these as you like
amy->save("amy.speaker");                    // Speaker::load("amy.speaker") in a later run of the program
o.prepared_speaker = amy;
```

A prepared speaker is for the model that made it, in every dtype; another model refuses it. In a directory of voices, `amy.speaker` is the voice `amy`.

| | The voice is |
|---|---|
| Kokoro and StyleTTS 2, Supertonic, Phonon, SpeechT5 | numbers: `speaker_embeddings`, or by name |
| Chatterbox, also Turbo and Multilingual | a recording, `speaker_audio`, or what was made of one, `prepared_speaker` |
| Pocket TTS | the same, or by name |
| Qwen3-TTS, the Base models | a recording or what was made of one, without the text that is spoken in it |
| MOSS-TTS-Nano | the same; without one it makes a voice up |
| OuteTTS | `speaker`, a file of the outetts library, which also makes them |
| Orpheus | a name before the text: `tara: Hello there.` |

### Models

VITS and MMS, Kokoro and StyleTTS 2, Supertonic (1 to 3), Phonon, Pocket TTS, Qwen3-TTS, MOSS-TTS-Nano, SpeechT5, OuteTTS, Orpheus, Chatterbox, Bert-VITS2 and MusicGen work. Some read phonemes, or pinyin, instead of letters. Link `transformers::phonemizers` for functions that make them ([phonemizer.h](../include/transformers/phonemizer.h)), or set `phonemize` to one of your own:

```cpp
#include <transformers/phonemizer.h>

o.phonemize = phonemis("en-us", "Phonemis/data/en-us");        // Kokoro
o.phonemize = pinyin("cpp-pinyin/data/dialects/mandarin");     // Bert-VITS2, the only one that needs pinyin
o.phonemize = chinese_and_words(pinyin(dictionary), phonemis("en-us", data)); // the same, for Chinese with English words
```

The multilingual models read the language from the text: `<ja>こんにちは。</ja>` for Supertonic 2 and 3, `[zh]你好。` for Qwen3-TTS, which else finds out by itself, and for Chatterbox Multilingual, which reads Chinese much better in simplified characters. The repo of the latter needs a `config.json`, as [BricksDisplay/chatterbox-multilingual-ONNX](https://huggingface.co/BricksDisplay/chatterbox-multilingual-ONNX) has it.

Pocket TTS is not among the models that [Optimum](https://github.com/huggingface/optimum-onnx) knows, but its `onnx_export_from_model` exports it with `custom_onnx_configs` and `fn_get_submodels`. These graphs are needed, in `onnx/`:

| Graph | Inputs | Outputs |
|---|---|---|
| `model` | `input_ids`, `audio_prompt_latents`, `attention_mask`, `position_ids`, `noise`, `past_key_values.audio_latents`, `past_key_values.N.key` and `.value` | `audio_latents`, `eos_logits`, `present.*` |
| `mimi_decoder` | `audio_latents`, `num_frames` | `audio_values`, `audio_lengths` |
| `mimi_encoder`, for voices of recordings | `input_values` | `audio_prompt_latents` |

[BricksDisplay/Qwen3-TTS-12Hz-0.6B-Base-ONNX](https://huggingface.co/BricksDisplay/Qwen3-TTS-12Hz-0.6B-Base-ONNX) has Qwen3-TTS. It is exported in the same way, from the model in the format of transformers, whose `processor_config.json` it needs too:

| Graph | Inputs | Outputs |
|---|---|---|
| `embed_tokens` | `input_ids` | `inputs_embeds`, after the projection |
| `embed_codes` | `input_ids` [batch, frames, codes], with all codebooks one after the other in one vocabulary | `inputs_embeds`, the sum of the codes |
| `decoder_model_merged` | `inputs_embeds`, `attention_mask`, `position_ids`, `past_key_values.*` | `logits`, `hidden_states`, `present.*` |
| `code_predictor` | the same | `logits` of codebooks 2 to 16, `present.*` |
| `speaker_encoder` | `input_features` | `speaker_embeddings` |
| `codec_decode` | `audio_codes` | `audio_values` |

Qwen3-TTS runs small graphs many times for each second of speech. On a computer with many cores, set `intra_op_threads` to 8 or less: with all 32 of one, it took four times as long.

[BricksDisplay/MOSS-TTS-Nano-100M-ONNX](https://huggingface.co/BricksDisplay/MOSS-TTS-Nano-100M-ONNX) has MOSS-TTS-Nano. It is exported in the same way, with the codec MOSS-Audio-Tokenizer-Nano as two of its graphs. The original repo has a SentencePiece model, of which a `tokenizer.json` must be made, and no `generation_config.json`: its demo has `temperature` 0.8, `top_k` 25, `top_p` 0.95 and `repetition_penalty` 1.2. `input_ids` have the vocabulary of the text and then the codebooks, one after the other:

| Graph | Inputs | Outputs |
|---|---|---|
| `embed_tokens` | `input_ids` [batch, steps, tokens] | `inputs_embeds`, the sum of the tokens of each step |
| `decoder_model_merged` | `inputs_embeds`, `attention_mask`, `position_ids`, `past_key_values.*` | `hidden_states` of the last step, `present.*` |
| `code_predictor` | the same | `logits`: to go on, to end, and then the codes of each codebook; `present.*` |
| `codec_encode`, for voices | `input_values` [batch, 2, samples], `past_key_values.*` | `audio_codes`, `present.*` |
| `codec_decode` | `audio_codes` [batch, frames, 16], `past_key_values.*` | `audio_values` [batch, 2, samples], `present.*` |

Its codec looks several seconds back. With the cache it takes the sound in parts, and its memory does not grow with the length. The two channels are mixed into one. With a voice, texts of more than 50 tokens are spoken in parts, with a short pause after each. 4 bits are too few for the codec: use 8 for its weights.

OuteTTS and Orpheus need a codec, which makes sound of what the model writes: WavTokenizer for OuteTTS 0.2 and 0.3, DAC for 1.0, and [SNAC](https://huggingface.co/onnx-community/snac_24khz-ONNX) for Orpheus. Give it as `LoadOptions::parts["codec"]`, or copy its `onnx/model.onnx` (`decoder_model.onnx` of SNAC) to `onnx/codec_decode.onnx`, and `model_int8.onnx` to `codec_decode_int8.onnx`, in the directory of the model. Then one GTUF file has both. `graph_dtypes["codec_decode"]` chooses its dtype; without that it is `dtype`, or what there is when the codec does not have this one.

A function of your own for Bert-VITS2 gets two kinds of text: Chinese characters, for which it returns the pinyin of each ("ni2 hao3"), and a word of another script, for which it returns IPA ("hɛlˈoʊ"). The model reads these words with the sounds of English.

| | [Phonemis](https://github.com/software-mansion-labs/Phonemis) | [cpp-pinyin](https://github.com/wolfgitpr/cpp-pinyin) |
|---|---|---|
| For | English, German, Spanish, French, Hindi, Italian, Polish, Portuguese and Chinese to phonemes | Chinese to pinyin |
| License of the code | MIT | Apache-2.0 |
| Data, which the application brings | 7 to 14 MB for each language; `tagger.json` for English is only for non-commercial use, and off | 0.4 MB, CC BY-SA 4.0 |
| Leave it out | `-DTFCPP_PHONEMIS=OFF`; it needs C++20 | `-DTFCPP_PINYIN=OFF` |
