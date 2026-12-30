#include "core/register.h"
#include "transformers/models.h"
#include "transformers/voices.h"
#include "utils/hash.h"

namespace transformers {

namespace {

// The same for every dtype. Models of one kind can have the same config and still not understand each other's voices, as Chatterbox and
// its multilingual one do, but then their tokenizers differ.
std::string name_of(const ModelContext & context) {
    Hash       hash;
    const auto text = context.source().get("tokenizer.json")->text();
    hash.add(text.data(), text.size());
    return context.config().value("model_type", std::string()) + " " + hash.text();
}

class TextToAudioPipeline final : public Pipeline<TextToAudio> {
public:
    explicit TextToAudioPipeline(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<TextToAudioModel>()) {
        if (model_->speaker_sampling_rate()) name_ = name_of(context);
    }

    std::vector<Audio> run_all(const std::vector<std::string> & inputs, const Options & options) override {
        if (options.prepared_speaker && name_.empty()) throw Error("the model does not take prepared speakers");
        const std::string made_by = options.prepared_speaker ? options.prepared_speaker->model() : ""; // empty: a file that comes with the model
        if (!made_by.empty() && made_by != name_) throw Error("the speaker was made by another model, so this one cannot use it");
        std::vector<Audio> out;
        for (const auto & text : inputs) out.push_back(model_->generate(model_->encode(*tokenizer_, text, options), options));
        return out;
    }

    int speaker_sampling_rate() const override { return model_->speaker_sampling_rate(); }

    std::shared_ptr<const Speaker> create_speaker(const Audio & recording, const StopToken & stop) override {
        const StopScope scope(stop);
        const int       rate = speaker_sampling_rate();
        if (rate && recording.samples.empty()) throw Error("the recording is empty");
        if (rate && recording.sampling_rate != rate) throw Error("the recording must have " + std::to_string(rate) + " samples per second, not " + std::to_string(recording.sampling_rate));
        std::map<std::string, Tensor> values;
        for (const auto & [name, value] : model_->encode_speaker(recording)) values.emplace(name, value->to_cpu());
        return std::make_shared<Speaker>(name_, std::move(values));
    }

private:
    std::shared_ptr<const Tokenizer>  tokenizer_;
    std::unique_ptr<TextToAudioModel> model_;
    std::string                       name_; // for speakers; empty when the model takes none
};

} // namespace

std::shared_ptr<const Speaker> Speakers<TextToAudio>::create_speaker(const Audio &, const StopToken &) { throw Error("the model does not speak like a recording"); }
ValueMap                       TextToAudioModel::encode_speaker(const Audio &) { throw Error("the model does not speak like a recording"); }

ValueMap TextToAudioModel::encode(const Tokenizer & tokenizer, const std::string & given, const TextToAudio::Options & options) const {
    const auto [text, special_tokens] = prompt(given, options);
    if (special_tokens) return encode_batch(tokenizer, { text });
    EncodeOptions plain;
    plain.add_special_tokens = false;
    const auto  ids          = tokenizer.encode(text, std::nullopt, plain).ids;
    const Shape shape{ 1, static_cast<int64_t>(ids.size()) };
    return { { "input_ids", make_value(to_integers(DType::i64, shape, ids)) }, { "attention_mask", make_value(to_integers(DType::i64, shape, std::vector<int64_t>(ids.size(), 1))) } };
}

TFCPP_REGISTER(text_to_audio) {
    registry.add<TextToAudio>({
        TextToAudioModel::name,
        [](const ModelContext & c) { return c.supports<TextToAudioModel>(); },
        [](ModelContext & c) { return std::make_unique<TextToAudioPipeline>(c); },
    });
}

} // namespace transformers
