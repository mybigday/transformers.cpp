#pragma once

#include "core/register.h"
#include "pipeline/common/generated_text.h"
#include "transformers/error.h"
#include "transformers/registry.h"

#include <algorithm>
#include <type_traits>

namespace transformers {

// The pipeline of the tasks whose prompt can have images and audio
template <class Task> class MultimodalGenerator final : public Pipeline<Task> {
public:
    using Input   = typename Task::Input;
    using Options = typename Task::Options;
    using Output  = typename Task::Output;

    explicit MultimodalGenerator(ModelContext & context)
        : tokenizer_(context.tokenizer()), processor_(context.processor()), model_(context.load<MultimodalLanguageModel>()), defaults_(with_end_token(model_->defaults(), *tokenizer_)), chats_(context, tokenizer_) {}

    std::vector<Output> run_all(const std::vector<Input> & inputs, const Options & options) override {
        if constexpr (std::is_same_v<Task, AnyToAny>) {
            const auto can = model_->output_modalities();
            if (std::find(can.begin(), can.end(), options.output) == can.end()) {
                std::string names;
                for (const auto modality : can) names += (names.empty() ? "" : ", ") + std::string(name_of(modality));
                throw Error(std::string("the model cannot make ") + name_of(options.output) + ", only: " + names);
            }
        }
        std::vector<Output> out;
        const auto          make = [&](const Input & input) -> Output {
            ProcessorInput all;
            const auto     text    = prompt_text(input.prompt, *tokenizer_);
            all.texts              = { text };
            all.images             = input.images;
            all.audios             = input.audios;
            all.add_special_tokens = !input.prompt.chat_options; // the template has them
            auto prompt            = model_->encode((*processor_)(all), options.cache.get());
            if constexpr (std::is_same_v<Task, AnyToAny>) {
                if (options.output != Modality::text) return media(prompt, options);
            }
            Output one;
            static_cast<TextGeneration::Output &>(one) = std::move(generate_texts(model_->decoder(), tokenizer_, { std::move(prompt.ids) }, { chats_.read(input.prompt, text, options) }, defaults_, options, std::move(prompt.context), out.size()).at(0));
            if (!input.images.empty()) one.regions = processor_->find_regions(one.ids, text, input.images[0]);
            return one;
        };
        for (const auto & input : inputs) out.push_back(until_stopped([&] { return make(input); })); // one by one: images and audio differ in what they need
        return out;
    }

private:
    static const char * name_of(Modality modality) { return modality == Modality::text ? "text" : modality == Modality::image ? "images" : "audio"; }

    Output media(const MultimodalLanguageModel::Prompt & prompt, const Options & options) const {
        auto   made = model_->generate(prompt, options);
        Output one;
        one.text          = tokenizer_->decode(made.ids);
        one.ids           = std::move(made.ids);
        one.prompt_tokens = prompt.ids.size();
        one.finish        = made.finish;
        one.images        = std::move(made.images);
        one.audio         = std::move(made.audio);
        return one;
    }

    std::shared_ptr<const Tokenizer>         tokenizer_;
    std::shared_ptr<const Processor>         processor_;
    std::unique_ptr<MultimodalLanguageModel> model_;
    GenerationOptions                        defaults_;
    ChatReader                               chats_;
};

template <class Task> void add_multimodal_generator(Registry & registry) {
    registry.add<Task>({
        MultimodalLanguageModel::name,
        [](const ModelContext & c) { return c.supports<MultimodalLanguageModel>(); },
        [](ModelContext & c) { return std::make_unique<MultimodalGenerator<Task>>(c); },
    });
}

} // namespace transformers
