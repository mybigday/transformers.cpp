#include "core/register.h"
#include "models/common/text_to_audio.h"

#include <array>

namespace transformers {

namespace {

constexpr int     kRate = 24000;
constexpr int64_t kBook = 4096; // codes of a codebook

std::string token(int64_t n) { return "<custom_token_" + std::to_string(n) + ">"; }

// Orpheus: a language model that writes the codes of SNAC, seven for each frame. The codec is another model,
// LoadOptions::parts["codec"], or the graph "codec_decode" of this one.
class Orpheus final : public TextToAudioModel {
public:
    explicit Orpheus(ModelContext & context) : lm_(context.load<CausalLanguageModel>()), codec_(context.part_or_graph("codec", "codec_decode")) {
        const auto tokenizer = context.tokenizer();
        const auto id_of     = [&](int64_t n) {
            const auto id = tokenizer->token_to_id(token(n));
            if (!id) throw Error("the tokenizer has no token '" + token(n) + "'");
            return *id;
        };
        begin_                       = tokenizer->special_token("bos_token").value_or("<|begin_of_text|>");
        first_                       = id_of(10); // the others follow it
        defaults_.eos_token_id       = { id_of(2) };
        defaults_.do_sample          = true;
        defaults_.temperature        = 0.6;
        defaults_.top_p              = 0.8;
        defaults_.repetition_penalty = 1.3;
        const auto inputs = codec_->session("model").inputs();
        if (inputs.size() != 3) throw Error("the codec must be SNAC for 24000 samples per second, which has 3 codebooks");
        for (size_t i = 0; i < 3; ++i) books_[i] = inputs[i].name;
    }

    static bool matches(const ModelContext & context) {
        if (!context.has_architecture("ForCausalLM")) return false;
        const auto file = context.source().find("tokenizer.json");
        return file && file->text().find("\"" + token(10 + 7 * kBook - 1) + "\"") != std::string::npos;
    }

    // The voice is a name before the text: "tara: Hello."
    Prompt prompt(const std::string & given, const TextToAudio::Options & options) const override {
        return { token(3) + begin_ + TextToAudioModel::prompt(given, options).text + "<|eot_id|>" + token(4) + token(5) + token(1), false };
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & given) override {
        const Tensor ids     = tokens.at("input_ids")->to_cpu();
        auto         options = given.with_defaults(defaults_).with_defaults(lm_->defaults());
        if (!given.max_new_tokens && !given.max_length) options.max_new_tokens = 1200, options.max_length.reset();
        const auto chosen = transformers::generate(lm_->decoder(), { { ids.as<int64_t>(), ids.as<int64_t>() + ids.count() } }, options).at(0).ids;

        // Each place of a frame has codes of its own
        std::vector<int64_t> codes;
        for (const int64_t id : chosen) {
            const int64_t code = id - first_ - static_cast<int64_t>(codes.size() % 7) * kBook;
            if (code >= 0 && code < kBook) codes.push_back(code);
        }
        const size_t frames = codes.size() / 7;
        if (!frames) return { {}, kRate };
        std::array<std::vector<int64_t>, 3> books;
        for (size_t f = 0; f < frames; ++f) {
            static constexpr size_t kBookOf[] = { 0, 1, 2, 2, 1, 2, 2 };
            for (size_t i = 0; i < 7; ++i) books[kBookOf[i]].push_back(codes[f * 7 + i]);
        }
        ValueMap values;
        for (size_t i = 0; i < 3; ++i) values[books_[i]] = make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(books[i].size()) }, books[i]));
        return to_audio(*codec_->run("model", values).begin()->second, kRate);
    }

private:
    std::unique_ptr<CausalLanguageModel> lm_;
    std::shared_ptr<Model>               codec_;
    std::string                          begin_;
    std::array<std::string, 3>           books_;
    int64_t                              first_;
    GenerationOptions                    defaults_;
};

} // namespace

TFCPP_REGISTER(orpheus) {
    registry.add<TextToAudioModel>({
        "orpheus",
        [](const ModelContext & c) { return Orpheus::matches(c); },
        [](ModelContext & c) { return std::make_unique<Orpheus>(c); },
    });
}

} // namespace transformers
