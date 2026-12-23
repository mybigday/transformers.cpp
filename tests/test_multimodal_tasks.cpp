// The tasks that answer questions about images and audio, with graphs that are functions; and the prompts of processors.
#include "fake_backend.h"
#include "models/common/encoder_feature_cache.h"
#include "models/common/multimodal_model.h"
#include "processor/image_transforms.h"
#include "transformers/conversation.h"
#include "transformers/model.h"
#include "transformers/pipeline.h"
#include "transformers/registry.h"

#include <algorithm>
#include <cmath>

using namespace transformers;
using json = nlohmann::json;
using Ids  = std::vector<int64_t>;

namespace {

// Words are tokens: "a" to "j" are 0 to 9, and the special ones follow.
const std::vector<std::string> kSpecial{ "<image>", "<end>", "<|image_pad|>", "<|audio|>", "<s>" };
constexpr int64_t              kImage = 10, kEnd = 11, kPad = 12, kAudio = 13, kStart = 14, kWords = 80;

json tokenizer(const std::vector<std::string> & more = {}) {
    json vocab, added = json::array();
    for (int i = 0; i < 10; ++i) vocab[std::string(1, static_cast<char>('a' + i))] = i;
    for (size_t i = 0; i < kSpecial.size(); ++i) added.push_back({ { "id", 10 + i }, { "content", kSpecial[i] }, { "special", true } });
    for (size_t i = 0; i < more.size(); ++i) {
        if (std::find(kSpecial.begin(), kSpecial.end(), more[i]) != kSpecial.end()) continue;
        added.push_back({ { "id", 15 + i }, { "content", more[i] }, { "special", true } });
    }
    return { { "added_tokens", added }, { "pre_tokenizer", { { "type", "Whitespace" } } }, { "model", { { "type", "WordLevel" }, { "vocab", vocab }, { "unk_token", "a" } } } };
}

ValuePtr floats(Shape shape, const std::vector<float> & values) { return make_value(Tensor::from(DType::f32, std::move(shape), values)); }

struct Repo {
    TempDir                      tmp;
    std::shared_ptr<FakeBackend> backend = std::make_shared<FakeBackend>();
    std::vector<float>           seen;      // the first number of each embedding that the decoder got
    Ids                          positions; // [axes, tokens] of the last run
    Ids                          script;    // what the decoder says
    size_t                       said = 0, embedded = 0;

    Repo(json config, json processor, json image) {
        write(tmp.path / "config.json", config.dump());
        write(tmp.path / "generation_config.json", json{ { "eos_token_id", kEnd } }.dump());
        write(tmp.path / "tokenizer.json", tokenizer().dump());
        write(tmp.path / "processor_config.json", processor.dump());
        write(tmp.path / "preprocessor_config.json", image.dump());
        graph("embed_tokens", { { info("input_ids", DType::i64, { -1, -1 }) }, { info("inputs_embeds", DType::f32, { -1, -1, 2 }) }, [this](const ValueMap & in) {
            const Tensor ids = in.at("input_ids")->to_cpu();
            Tensor       out(DType::f32, { ids.shape()[0], ids.shape()[1], 2 });
            for (size_t i = 0; i < ids.count(); ++i) out.as<float>()[2 * i] = static_cast<float>(ids.as<int64_t>()[i]);
            ++embedded;
            return ValueMap{ { "inputs_embeds", make_value(out) } };
        } });
    }
    void graph(const std::string & name, Graph g) {
        write(tmp.path / "onnx" / (name + ".onnx"), "x");
        backend->graphs[name] = std::move(g);
    }
    void decoder(int64_t axes, const char * name = "decoder_model_merged") {
        std::vector<ValueInfo> inputs{ info("inputs_embeds", DType::f32, { -1, -1, 2 }), info("attention_mask", DType::i64, { -1, -1 }), info("past_key_values.0.key", DType::f32, { -1, 1, -1, 1 }), info("past_key_values.0.value", DType::f32, { -1, 1, -1, 1 }) };
        inputs.push_back(info("position_ids", DType::i64, axes == 1 ? Shape{ -1, -1 } : Shape{ axes, -1, -1 }));
        graph(name, { inputs, { info("logits", DType::f32, { -1, -1, kWords }), info("present.0.key", DType::f32, { -1, 1, -1, 1 }), info("present.0.value", DType::f32, { -1, 1, -1, 1 }) }, [this](const ValueMap & in) {
            const Tensor x = in.at("inputs_embeds")->to_cpu(), past = in.at("past_key_values.0.key")->to_cpu(), at = in.at("position_ids")->to_cpu();
            const auto   count = x.shape()[1], before = past.shape()[2];
            CHECK(in.at("attention_mask")->shape()[1] == before + count);
            // The cache has the embeddings, so that `seen` is all of the text.
            Tensor keys(DType::f32, { 1, 1, before + count, 1 }), logits(DType::f32, { 1, count, kWords });
            std::copy_n(past.as<float>(), before, keys.as<float>());
            for (int64_t i = 0; i < count; ++i) keys.as<float>()[before + i] = x.as<float>()[2 * i];
            seen.assign(keys.as<float>(), keys.as<float>() + keys.count());
            positions.assign(at.as<int64_t>(), at.as<int64_t>() + at.count());
            logits.as<float>()[(count - 1) * kWords + script.at(said++)] = 1;
            return ValueMap{ { "logits", make_value(logits) }, { "present.0.key", make_value(keys) }, { "present.0.value", make_value(keys) } };
        } });
    }
};

Image picture(int width, int height, uint8_t colour = 128) {
    Image out = make_image({ width, height }, 3);
    std::fill(out.pixels.begin(), out.pixels.end(), colour);
    return out;
}

// Features that begin with 100
Graph encoder(const char * input, Shape shape, const char * output, int64_t count) {
    return { { info(input, DType::f32, std::move(shape)) }, { info(output, DType::f32, { -1, -1, 2 }) }, [output, count](const ValueMap & in) {
        const Tensor x = in.begin()->second->to_cpu();
        const auto   n = count * x.shape()[0];
        Tensor       out(DType::f32, { x.shape()[0], count, 2 });
        for (int64_t i = 0; i < n; ++i) out.as<float>()[2 * i] = static_cast<float>(100 + i) + x.as<float>()[0];
        return ValueMap{ { output, make_value(out) } };
    } };
}

void test_llava() {
    const json image{ { "image_processor_type", "CLIPImageProcessor" }, { "size", { { "height", 4 }, { "width", 4 } } }, { "do_center_crop", false }, { "image_mean", { 0, 0, 0 } }, { "image_std", { 1, 1, 1 } }, { "rescale_factor", 1.0 } };
    Repo       repo({ { "model_type", "llava" }, { "image_token_index", kImage } }, { { "processor_class", "LlavaProcessor" }, { "patch_size", 2 }, { "vision_feature_select_strategy", "default" }, { "num_additional_image_tokens", 1 } }, image);
    repo.graph("vision_encoder", encoder("pixel_values", { -1, 3, -1, -1 }, "image_features", 4));
    repo.decoder(1);
    const auto               p = pipeline<ImageTextToText>(repo.tmp.path, repo.backend);
    ImageTextToText::Options options;
    options.cache = std::make_shared<DecoderCache>();

    // The features take the places of the image.
    repo.script    = { 3, 4, kEnd };
    const auto out = p->run({ { "a <image> b" }, { picture(8, 8, 0) }, {} }, options);
    CHECK(out.ids == Ids({ 3, 4 }) && out.finish == FinishReason::stop && out.prompt_tokens == 6);
    CHECK(repo.seen == std::vector<float>({ 0, 100, 101, 102, 103, 1, 3, 4 }) && repo.positions == Ids({ 7 }));

    // The next turn goes on with the cache, though its embeddings are others in memory.
    const auto turn = [&](const std::string & text, const std::vector<Image> & images, size_t reused, const std::vector<float> & seen) {
        repo.said   = 0;
        repo.script = { kEnd };
        p->run({ { text }, images, {} }, options);
        if (options.cache->reused() != reused) std::fprintf(stderr, "'%s': %zu tokens were reused\n", text.c_str(), options.cache->reused());
        CHECK(options.cache->reused() == reused && repo.seen == seen);
    };
    turn("a <image> b d c", { picture(8, 8, 0) }, 7, { 0, 100, 101, 102, 103, 1, 3, 2 });
    turn("a <image> b d c", { picture(8, 8, 1) }, 1, { 0, 101, 102, 103, 104, 1, 3, 2 }); // another image
    turn("a <image> c", { picture(8, 8, 1) }, 5, { 0, 101, 102, 103, 104, 2 });          // shorter
    turn("a b", {}, 0, { 0, 1 });
    turn("a b c", {}, 2, { 0, 1, 2 });
    turn("a <image>", { picture(8, 8, 1) }, 0, { 0, 101, 102, 103, 104 });

    turn("a <image> <image>", { picture(8, 8, 0), picture(4, 4, 0) }, 1, { 0, 100, 101, 102, 103, 104, 105, 106, 107 });
    CHECK_ERROR(p->run({ { "a" }, { picture(8, 8) }, {} }, options), "0 times '<image>', but there are 1");
    CHECK_ERROR(p->run({ { "a <image>" }, {}, { Audio{ { 0 }, 16000 } } }, options), "audio");
    repo.backend->graphs["vision_encoder"] = encoder("pixel_values", { -1, 3, -1, -1 }, "image_features", 3);
    CHECK_ERROR(pipeline<ImageTextToText>(repo.tmp.path, repo.backend)->run({ { "a <image>" }, { picture(8, 8) }, {} }), "4 tokens for images, but the model made 3 features");
}

void test_moondream() { // its processor leaves it to the model to make room for the features
    Repo repo({ { "model_type", "moondream1" }, { "image_token_index", kImage } }, json::object(), { { "image_processor_type", "SiglipImageProcessor" }, { "processor_class", "SiglipProcessor" }, { "size", { { "height", 4 }, { "width", 4 } } } });
    repo.graph("vision_encoder", encoder("pixel_values", { -1, 3, -1, -1 }, "image_features", 3));
    repo.decoder(1);
    repo.script    = { kEnd };
    const auto out = pipeline<ImageTextToText>(repo.tmp.path, repo.backend)->run({ { "a <image> b" }, { picture(4, 4) }, {} });
    CHECK(out.prompt_tokens == 5 && repo.seen.size() == 5 && repo.seen[1] > 90 && repo.seen[4] == 1);
}

void test_places() { // of the tokens of an image, for Qwen2-VL and its relatives
    Repo repo({ { "model_type", "qwen2_vl" }, { "image_token_id", kPad }, { "vision_config", { { "spatial_merge_size", 2 } } } }, { { "processor_class", "Qwen2VLProcessor" } }, { { "image_processor_type", "Qwen2VLImageProcessor" }, { "patch_size", 2 }, { "merge_size", 2 }, { "min_pixels", 16 }, { "max_pixels", 1000 } });
    repo.graph("vision_encoder", { { info("pixel_values", DType::f32, { -1, 24 }), info("grid_thw", DType::i64, { -1, 3 }) }, { info("image_features", DType::f32, { -1, 2 }) }, [](const ValueMap & in) {
        const Tensor grid = in.at("grid_thw")->to_cpu();
        CHECK((grid.shape() == Shape{ 1, 3 }) && grid.as<int64_t>()[1] == 4 && grid.as<int64_t>()[2] == 6 && in.at("pixel_values")->shape()[0] == 24);
        return ValueMap{ { "image_features", floats({ 6, 2 }, { 100, 0, 101, 0, 102, 0, 103, 0, 104, 0, 105, 0 }) } };
    } });
    repo.decoder(3);
    repo.script = { kEnd };
    const auto p = pipeline<ImageTextToText>(repo.tmp.path, repo.backend);
    p->run({ { "a b <|image_pad|> c d" }, { picture(12, 8) }, {} });
    CHECK(repo.seen == std::vector<float>({ 0, 1, 100, 101, 102, 103, 104, 105, 2, 3 }));
    CHECK(repo.positions == Ids({ 0, 1, 2, 2, 2, 2, 2, 2, 5, 6, /**/ 0, 1, 2, 2, 2, 3, 3, 3, 5, 6, /**/ 0, 1, 2, 3, 4, 2, 3, 4, 5, 6 }));
    // The text after it goes on from there; and without images all three are the same.
    repo.said   = 0;
    repo.script = { 5, kEnd };
    p->run({ { "a b <|image_pad|> c d" }, { picture(12, 8) }, {} });
    CHECK(repo.positions == Ids({ 7, 7, 7 }));
    repo.said   = 0;
    repo.script = { kEnd };
    p->run({ { "a b" }, {}, {} });
    CHECK(repo.positions == Ids({ 0, 1, 0, 1, 0, 1 }));
}

void test_florence() {
    Repo repo({ { "model_type", "florence2" }, { "is_encoder_decoder", true }, { "text_config", { { "decoder_start_token_id", kStart } } } },
              json::object(), { { "image_processor_type", "CLIPImageProcessor" }, { "processor_class", "Florence2Processor" }, { "size", { { "height", 4 }, { "width", 4 } } }, { "do_center_crop", false },
                { "tasks_answer_post_processing_type", { { "<OD>", "description_with_bboxes" } } }, { "task_prompts_without_inputs", { { "<OD>", "c d" } } }, { "task_prompts_with_input", json::object() } });
    std::vector<std::string> places;
    for (int i = 0; i < 60; ++i) places.push_back("<loc_" + std::to_string(i * 10) + ">");
    write(repo.tmp.path / "tokenizer.json", tokenizer(places).dump());
    repo.graph("vision_encoder", encoder("pixel_values", { -1, 3, 4, 4 }, "image_features", 2));
    std::vector<float> read;
    repo.graph("encoder_model", { { info("inputs_embeds", DType::f32, { -1, -1, 2 }), info("attention_mask", DType::i64, { -1, -1 }) }, { info("last_hidden_state", DType::f32, { -1, -1, 2 }) }, [&](const ValueMap & in) {
        const Tensor x = in.at("inputs_embeds")->to_cpu();
        for (size_t i = 0; i < x.count(); i += 2) read.push_back(x.as<float>()[i]);
        return ValueMap{ { "last_hidden_state", in.at("inputs_embeds") } };
    } });
    repo.graph("decoder_model_merged", { { info("inputs_embeds", DType::f32, { -1, -1, 2 }), info("encoder_hidden_states", DType::f32, { -1, -1, 2 }), info("past_key_values.0.decoder.key", DType::f32, { -1, 1, -1, 1 }) }, { info("logits", DType::f32, { -1, -1, kWords }), info("present.0.decoder.key", DType::f32, { -1, 1, -1, 1 }) }, [&](const ValueMap & in) {
        const auto before = in.at("past_key_values.0.decoder.key")->shape()[2];
        CHECK(in.at("encoder_hidden_states")->shape()[1] == 4);
        if (before == 0) CHECK(in.at("inputs_embeds")->to_cpu().as<float>()[0] == static_cast<float>(kStart));
        Tensor logits(DType::f32, { 1, 1, kWords });
        logits.as<float>()[repo.script.at(static_cast<size_t>(before))] = 1;
        return ValueMap{ { "logits", make_value(logits) }, { "present.0.decoder.key", make_value(Tensor(DType::f32, { 1, 1, before + 1, 1 })) } };
    } });
    repo.script    = { 4, 15 + 10, 15 + 20, 15 + 30, 15 + 40, kEnd };
    const auto out = pipeline<ImageTextToText>(repo.tmp.path, repo.backend)->run({ { "<OD>" }, { picture(100, 200) }, {} });
    CHECK(read.size() == 4 && read[2] == 2 && read[3] == 3); // the features, and then the question of the task
    CHECK(out.text == "e" && out.regions.size() == 1 && out.regions[0].label == "e" && out.regions[0].corners.size() == 2);
    CHECK(std::abs(out.regions[0].corners[0].first - 10.05) < 1e-6 && std::abs(out.regions[0].corners[1].second - 80.1) < 1e-6);
}

void test_audio() {
    Repo repo({ { "model_type", "ultravox" }, { "audio_token_index", kAudio } }, { { "processor_class", "UltravoxProcessor" }, { "audio_placeholder", "<|audio|>" }, { "encoder_ds_factor", 320 }, { "stack_factor", 8 } }, { { "feature_extractor_type", "WhisperFeatureExtractor" }, { "feature_size", 80 }, { "sampling_rate", 16000 } });
    repo.graph("audio_encoder", { { info("audio_values", DType::f32, { -1, 80, -1 }) }, { info("audio_features", DType::f32, { -1, -1, 2 }) }, [](const ValueMap & in) {
        CHECK(in.at("audio_values")->shape()[2] == 100); // not 30 seconds
        return ValueMap{ { "audio_features", make_value(Tensor(DType::f32, { 1, 8, 2 })) } };
    } });
    repo.decoder(1);
    repo.script    = { 1, kEnd };
    const auto p   = pipeline<AudioTextToText>(repo.tmp.path, repo.backend);
    const auto out = p->run({ { "a <|audio|> b" }, {}, { Audio{ std::vector<float>(16000, 0.1f), 16000 } } });
    CHECK(out.text == " b" && out.prompt_tokens == 10 && repo.seen.size() == 11);
    CHECK_ERROR(p->run({ { "a <|audio|>" }, { picture(4, 4) }, {} }), "image");
}

// A model that makes more than text
class Painter final : public MultimodalModel {
public:
    using MultimodalModel::MultimodalModel;
    std::vector<Modality> output_modalities() const override { return { Modality::text, Modality::image, Modality::audio }; }
    Media                 generate(const Prompt & prompt, const AnyToAny::Options & options) const override {
        Media out;
        if (options.output == Modality::image) out.images = { picture(static_cast<int>(prompt.ids.size()), 1) };
        else out = { { 3, kEnd }, FinishReason::length, {}, Audio{ std::vector<float>(static_cast<size_t>(options.max_new_tokens.value_or(0))), 24000 } };
        return out;
    }
};

void test_any_to_any() {
    Repo repo({ { "model_type", "llava" }, { "image_token_index", kImage } }, { { "processor_class", "LlavaProcessor" }, { "patch_size", 2 }, { "vision_feature_select_strategy", "default" }, { "num_additional_image_tokens", 1 } },
              { { "image_processor_type", "CLIPImageProcessor" }, { "size", { { "height", 4 }, { "width", 4 } } }, { "do_center_crop", false } });
    repo.graph("vision_encoder", encoder("pixel_values", { -1, 3, -1, -1 }, "image_features", 4));
    repo.decoder(1);
    repo.script = { 3, 4, kEnd };
    const AnyToAny::Input in{ { "a <image> b" }, { picture(8, 8, 0) }, {} };
    AnyToAny::Options     options;
    { // text, as for the other tasks
        const auto p   = pipeline<AnyToAny>(repo.tmp.path, repo.backend);
        const auto out = p->run(in, options);
        CHECK(out.ids == Ids({ 3, 4 }) && out.prompt_tokens == 6 && out.images.empty() && !out.audio);
        options.output = Modality::audio;
        CHECK_ERROR(p->run(in, options), "cannot make audio, only: text");
    }
    Registry registry = Registry::builtin();
    registry.add<MultimodalLanguageModel>({ "painter", [](const ModelContext &) { return true; }, [](ModelContext & c) { return std::make_unique<Painter>(c); } });
    const auto p           = pipeline<AnyToAny>(repo.tmp.path, repo.backend, {}, &registry);
    options.max_new_tokens = 5;
    auto out               = p->run(in, options);
    CHECK(out.audio && out.audio->samples.size() == 5 && out.audio->sampling_rate == 24000 && out.text == "d" && out.finish == FinishReason::length && out.prompt_tokens == 6);
    options.output = Modality::image;
    out            = p->run(in, options);
    CHECK(out.images.size() == 1 && out.images[0].width == 6 && !out.audio && out.text.empty());
}

void test_conversation() {
    Repo repo({ { "model_type", "llava" }, { "image_token_index", kImage } }, { { "processor_class", "LlavaProcessor" }, { "patch_size", 2 }, { "vision_feature_select_strategy", "default" }, { "num_additional_image_tokens", 1 } },
              { { "image_processor_type", "CLIPImageProcessor" }, { "size", { { "height", 4 }, { "width", 4 } } }, { "do_center_crop", false }, { "image_mean", { 0, 0, 0 } }, { "image_std", { 1, 1, 1 } }, { "rescale_factor", 1.0 } });
    repo.graph("vision_encoder", encoder("pixel_values", { -1, 3, -1, -1 }, "image_features", 4));
    repo.decoder(1);
    write(repo.tmp.path / "tokenizer_config.json", json{ { "chat_template", "{% for m in messages %}{% if m.content is string %}{{ m.content }} {% else %}{% for p in m.content %}{{ '<image> ' if p.type == 'image' else p.text + ' ' }}{% endfor %}{% endif %}{% endfor %}" } }.dump());
    const auto        p = pipeline<AnyToAny>(repo.tmp.path, repo.backend);
    AnyToAny::Options options;
    options.cache = std::make_shared<DecoderCache>();

    // The images stay with their messages, and the cache with the chat.
    Conversation chat;
    chat.system("a").user({ picture(8, 8, 0), "b" });
    repo.script    = { 3, kEnd };
    const auto out = p->run(chat, options);
    CHECK(repo.seen == std::vector<float>({ 0, 100, 101, 102, 103, 1, 3 }) && out.message == R"({"role":"assistant","content":" d"})");
    chat.add(out.message).user({ "c", picture(8, 8, 1) });
    repo.said   = 0;
    repo.script = { kEnd };
    p->run(chat, options);
    CHECK(repo.seen.size() == 12 && repo.seen[4] == 103 && repo.seen[6] == 3 && repo.seen[7] == 2 && repo.seen[8] == 101 && options.cache->reused() == 7); // only the new image ran: 101 is the first of a run
    CHECK(chat.size() == 4 && chat.images().size() == 2 && chat.images()[1].pixels[0] == 1);

    // What the messages say
    chat.clear();
    chat.user({ "a", Audio{ { 0 }, 16000 } }).tool("f", "1", "x").assistant("b");
    CHECK(chat.messages() == R"([{"role":"user","content":[{"type":"text","text":"a"},{"type":"audio"}]},{"role":"tool","name":"f","tool_call_id":"x","content":"1"},{"role":"assistant","content":"b"}])");
    CHECK(chat.audios().size() == 1 && chat.images().empty());
    chat.clear();
    chat.add(R"({"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":{"z":1,"a":2}}}]})");
    CHECK(chat.messages() == R"([{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":{"z":1,"a":2}}}]}])");

    // From JSON, with a loader
    const std::string given = R"([{"role":"user","content":[{"type":"image","url":"5"},{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"6"}},{"type":"input_audio","input_audio":{"data":"7"}}]}])";
    CHECK_ERROR(chat.add(given), "no loader");
    Conversation loading([](const json & part) -> std::variant<Image, Audio> {
        if (part.contains("url")) return picture(std::stoi(part["url"].get<std::string>()), 1);
        if (part.contains("image_url")) return picture(std::stoi(part["image_url"]["url"].get<std::string>()), 1);
        return Audio{ { 0 }, 7 };
    });
    loading.add(given);
    CHECK(loading.images().size() == 2 && loading.images()[0].width == 5 && loading.images()[1].width == 6 && loading.audios().size() == 1 && loading.audios()[0].sampling_rate == 7);
    CHECK(loading.messages() == R"([{"role":"user","content":[{"type":"image"},{"type":"text","text":"a"},{"type":"image"},{"type":"audio"}]}])");
    // What is not the source stays, for templates such as that of TranslateGemma.
    loading.clear();
    loading.add(R"({"role":"user","content":[{"type":"image","source_lang_code":"en","target_lang_code":"zh-TW","url":"5"}]})");
    CHECK(loading.messages() == R"([{"role":"user","content":[{"type":"image","source_lang_code":"en","target_lang_code":"zh-TW"}]}])" && loading.images().size() == 1);
    loading.clear();
    loading.add(given);
    // Nothing is added when a part fails.
    CHECK_ERROR(loading.add(R"([{"role":"user","content":[{"type":"image","url":"5"}]},{"role":"user","content":[{"type":"audio","url":"5"}]}])"), "did not return audio");
    CHECK_ERROR(loading.add(R"({"role":"user","content":[{"type":"video","url":"5"}]})"), "videos");
    CHECK_ERROR(loading.add("{"), "not valid JSON");
    CHECK_ERROR(loading.add(R"({"content":"a"})"), "role");
    CHECK(loading.size() == 1 && loading.images().size() == 2);
}

// How much room the prompt has for images of some sizes; the numbers are those of transformers.
void test_prompts() {
    const auto registry = Registry::builtin();
    const auto tokens   = [&](const json & config, const json & image, const std::string & token, const std::vector<Image> & images) {
        const auto  processor = registry.create_processor(image, config, Tokenizer::from_json(tokenizer({ token }).dump()));
        std::string text;
        for (size_t i = 0; i < images.size(); ++i) text += token + " ";
        const auto   out = (*processor)({ { text }, images, {} });
        const Tensor ids = out.at("input_ids")->to_cpu();
        const auto   id  = processor->tokenizer().token_to_id(token).value();
        return std::count(ids.as<int64_t>(), ids.as<int64_t>() + ids.count(), id);
    };
    const json qwen{ { "image_processor_type", "Qwen2VLImageProcessor" }, { "patch_size", 14 }, { "min_pixels", 3136 }, { "max_pixels", 12845056 } };
    CHECK(tokens({ { "processor_class", "Qwen2VLProcessor" } }, qwen, "<|image_pad|>", { picture(640, 480) }) == 391);
    CHECK(tokens({ { "processor_class", "Qwen2VLProcessor" } }, qwen, "<|image_pad|>", { picture(640, 480), picture(97, 143) }) == 391 + 15);
    CHECK_ERROR(tokens({ { "processor_class", "Qwen2VLProcessor" } }, qwen, "<|image_pad|>", { picture(2, 1000) }), "200 times");
    const json pixtral{ { "image_processor_type", "PixtralImageProcessor" }, { "patch_size", { { "height", 14 }, { "width", 14 } } }, { "size", { { "longest_edge", 1540 } } } };
    CHECK(tokens({ { "processor_class", "PixtralProcessor" }, { "patch_size", 14 }, { "spatial_merge_size", 2 }, { "image_token", "[IMG]" } }, pixtral, "[IMG]", { picture(640, 480) }) == 18 * 23);
}

// What an encoder made is kept for the images and audio that are still in the prompt.
void test_features() {
    std::vector<size_t> runs; // how many things in each
    const auto          encoder = [&](std::vector<ValueInfo> inputs) {
        return std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "encoder", std::make_shared<FakeSession>(Graph{ std::move(inputs), { info("features", DType::f32, { -1, -1, 2 }) }, [&](const ValueMap & in) {
            // Two features for each row, with its first number
            const Tensor x    = in.begin()->second->to_cpu();
            const auto   rows = x.shape()[0];
            const size_t size = x.count() / static_cast<size_t>(rows);
            Tensor       out(DType::f32, { rows, 2, 2 });
            for (int64_t r = 0; r < rows; ++r) std::fill_n(out.as<float>() + 4 * r, 4, x.as<float>()[static_cast<size_t>(r) * size]);
            runs.push_back(static_cast<size_t>(rows));
            return ValueMap{ { "features", make_value(out) } };
        } }) } });
    };
    const auto images = [](std::vector<float> values) {
        Tensor x(DType::f32, { static_cast<int64_t>(values.size()), 3, 4, 4 });
        for (size_t i = 0; i < values.size(); ++i) std::fill_n(x.as<float>() + 48 * i, 48, values[i]);
        return std::vector<ValueMap>{ { { "pixel_values", make_value(x) } } };
    };
    const auto   vision = encoder({ info("pixel_values", DType::f32, { -1, 3, 4, 4 }) });
    DecoderCache cache;
    using Runs       = std::vector<size_t>;
    const auto check = [&](const std::vector<float> & values, const Runs & expected) {
        runs.clear();
        const Tensor out = encode_features(vision, "encoder", "features", images(values), &cache);
        CHECK(runs == expected && out.shape() == Shape({ static_cast<int64_t>(2 * values.size()), 2 }));
        for (size_t i = 0; i < out.count(); ++i) CHECK(out.as<float>()[i] == values[i / 4]);
    };
    check({ 1 }, { 1 });
    check({ 1 }, {});
    check({ 1, 2, 3 }, { 2 });    // only the new ones, together
    check({ 4, 1, 5 }, { 1, 1 }); // around one that is known
    check({ 2 }, { 1 });          // was dropped
    check({ 2, 2 }, {});
    cache.clear();
    check({ 2 }, { 1 });
    runs.clear();
    encode_features(encoder({ info("pixel_values", DType::f32, { -1, 3, 4, 4 }) }), "encoder", "features", images({ 2 }), &cache); // another model
    CHECK(runs == Runs{ 1 });

    // Audio runs one by one, and is the same with more padding.
    const auto hearing = encoder({ info("input_features", DType::f32, { -1, -1, 2 }) });
    const auto sounds  = [](const std::vector<int64_t> & frames) {
        const auto rows = static_cast<int64_t>(frames.size()), most = *std::max_element(frames.begin(), frames.end());
        Tensor     x(DType::f32, { rows, most, 2 }), mask(DType::boolean, { rows, most });
        for (int64_t r = 0; r < rows; ++r) {
            const auto n = frames[static_cast<size_t>(r)];
            std::fill_n(x.as<float>() + r * most * 2, n * 2, static_cast<float>(n));
            std::fill_n(mask.as<uint8_t>() + r * most, n, uint8_t(1));
        }
        return std::vector<ValueMap>{ { { "input_features", make_value(x) }, { "input_features_mask", make_value(mask) } } };
    };
    runs.clear();
    encode_features(hearing, "encoder", "features", sounds({ 3 }), &cache);
    encode_features(hearing, "encoder", "features", sounds({ 3, 7 }), &cache);
    CHECK((runs == Runs{ 1, 1 }));
    encode_features(hearing, "encoder", "features", sounds({ 3, 7, 5 }), nullptr);
    CHECK((runs == Runs{ 1, 1, 1, 1, 1 }));
}

} // namespace

int main() {
    try {
        test_llava();
        test_moondream();
        test_places();
        test_florence();
        test_audio();
    test_any_to_any();
    test_conversation();
    test_features();
        test_prompts();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::puts("ok");
}
