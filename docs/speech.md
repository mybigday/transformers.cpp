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
| Parakeet TDT, Zipformer and Zapformer transducers | the same | overlapping windows, decoded as one |
| streaming Zipformer transducer | the same | as it comes |

`num_beams` searches for the best text among several, which takes longer and makes fewer mistakes. It works for models that generate text, unless their decoder takes one sequence only, and for transducers. `hotwords` makes names and other words more likely that the model would not expect:

```cpp
o.num_beams = 4;
o.hotwords  = { "Kubernetes", "BRICKS" }; // as they should be written
```

A higher `hotwords_score` finds more of them, but also some that nobody said, and from about 3 on Whisper can repeat them without end.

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

Other models speak like a recording: a few seconds as `speaker_audio`, with as many samples per second as `speaker_sampling_rate()` tells. They have to listen to that first. For a voice that is used again, do this once:

```cpp
auto amy = speak->create_speaker(recording); // keep as many of these as you like
amy->save("amy.speaker");                    // Speaker::load("amy.speaker") in a later run of the program
o.prepared_speaker = amy;
```

A prepared speaker is for the model that made it, in every dtype; another model refuses it. In a directory of voices, `amy.speaker` is the voice `amy`.

| The voice is | Models |
|---|---|
| numbers, `speaker_embeddings`, or a name | Kokoro and StyleTTS 2, Supertonic, Phonon, SpeechT5 |
| a recording, `speaker_audio`, or what was made of one, `prepared_speaker` | Chatterbox, Qwen3-TTS (Base), MOSS-TTS-Nano, Pocket TTS, which also has names |
| `speaker`, a file of the outetts library | OuteTTS |
| a name before the text, `tara: Hello there.` | Orpheus |
| nothing to choose | VITS and MMS, Bert-VITS2, MusicGen |

[BricksDisplay](https://huggingface.co/BricksDisplay) has ONNX files of some of these models.

### Languages

Multilingual models read the language from the text, in the form that each was trained with: `<ja>こんにちは。</ja>` for Supertonic, `[zh]你好。` for Chatterbox and Qwen3-TTS.

### Phonemes

Some models read phonemes, or pinyin, instead of letters. Link `transformers::phonemizers` for functions that make them ([phonemizer.h](../include/transformers/phonemizer.h)), or set `phonemize` to one of your own:

```cpp
#include <transformers/phonemizer.h>

o.phonemize = phonemis("en-us", "Phonemis/data/en-us");    // Kokoro
o.phonemize = pinyin("cpp-pinyin/data/dialects/mandarin"); // Bert-VITS2
```

| | [Phonemis](https://github.com/software-mansion-labs/Phonemis) | [cpp-pinyin](https://github.com/wolfgitpr/cpp-pinyin) |
|---|---|---|
| For | English, German, Spanish, French, Hindi, Italian, Polish, Portuguese and Chinese to phonemes | Chinese to pinyin |
| License of the code | MIT | Apache-2.0 |
| Data, which the application brings | 7 to 14 MB for each language; `tagger.json` for English is only for non-commercial use, and off | 0.4 MB, CC BY-SA 4.0 |
| Leave it out | `-DTFCPP_PHONEMIS=OFF`; it needs C++20 | `-DTFCPP_PINYIN=OFF` |

### Codecs

A language model that writes the codes of a separate codec, such as OuteTTS or Orpheus, needs that codec too: WavTokenizer (0.2 and 0.3) or DAC (1.0) for OuteTTS, and SNAC for Orpheus. Give it as `LoadOptions::parts["codec"]`, or copy its graph to `onnx/codec_decode.onnx` in the directory of the model; then one GTUF file has both. `graph_dtypes["codec_decode"]` chooses its dtype.
