# Images, audio and text

```cpp
auto answer = pipeline<ImageTextToText>("SmolVLM-256M-Instruct", make_ort_backend(), options);

Conversation chat; // transformers/conversation.h
chat.user({ image, "What is this?" });
auto out = answer->run(chat, o); // the options of text generation
chat.add(out.message);
chat.user("And what is next to it?");
out = answer->run(chat, o);
```

With a `DecoderCache` in the options, a later turn encodes only images and audio that are new, and computes only the tokens that are new.

Messages can also be JSON, as `transformers` and OpenAI have them. The library opens no files and has no network, so a function of yours gets what a part of a message names:

```cpp
Conversation chat([](const nlohmann::json & part) -> std::variant<Image, Audio> { return my_image(part.at("url")); });
chat.add(R"({"role": "user", "content": [{"type": "image", "url": "cats.jpg"}, {"type": "text", "text": "What is this?"}]})");
chat.options.tools = tools;
```

`chat.tool("get_weather", result)` adds what a tool returned. Text generation takes a `Conversation` too, when it has only text. The input can also be a prompt with its images and audio, `{ prompt, images, audios }`. Phi-3.5 vision and Ultravox need that, because their chat templates take only text: write their placeholders, such as `<|image_1|>` and `<|audio|>`, in the message.

These were compared with `transformers` or transformers.js: LLaVA, moondream2, Idefics3 and SmolVLM, LFM2-VL and LFM3-VL, Qwen2-VL, Qwen3.5, GLM-OCR, LightOnOCR, FastVLM, Phi-3.5 vision, PaliGemma 2, Gemma 3n and 4, and Florence-2, whose places are in `regions`. For audio: Ultravox, Voxtral, Granite Speech, Gemma 3n and 4.

`any-to-any` takes the same input. `Options::output` says what to make, text by default; the output also has room for `images` and `audio`. So far none of the built-in models makes more than text. One of your own can: it implements `output_modalities()` and `generate()` of `MultimodalLanguageModel`.
