#include "served_model.h"

#include "api_error.h"
#include "media.h"
#include "transformers/error.h"
#include "transformers/model.h"
#include "transformers/registry.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace transformers::serve {

StopWhen::StopWhen(IsCancelled cancelled) {
    if (!cancelled) return;
    thread_ = std::thread([this, cancelled = std::move(cancelled)] {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!changed_.wait_for(lock, std::chrono::milliseconds(100), [&] { return done_; })) {
            if (!cancelled()) continue;
            stop_.request();
            return;
        }
    });
}

StopWhen::~StopWhen() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        done_ = true;
    }
    changed_.notify_all();
    if (thread_.joinable()) thread_.join();
}

Queue::Turn::Turn(Queue & queue, const IsCancelled & cancelled) : queue_(queue) {
    std::unique_lock<std::mutex> lock(queue_.mutex_);
    queue_.waiting_.push_back(this);
    while (queue_.waiting_.front() != this) {
        queue_.changed_.wait_for(lock, std::chrono::milliseconds(200));
        if (queue_.waiting_.front() != this && cancelled && cancelled()) {
            queue_.waiting_.erase(std::find(queue_.waiting_.begin(), queue_.waiting_.end(), this));
            throw Cancelled();
        }
    }
}

Queue::Turn::~Turn() {
    {
        const std::lock_guard<std::mutex> lock(queue_.mutex_);
        queue_.waiting_.pop_front();
    }
    queue_.changed_.notify_all();
}

ServedModel::ServedModel(std::string name, ModelSourcePtr source, std::shared_ptr<Backend> backend, ModelSettings settings, std::shared_ptr<const Registry> registry)
    : name_(std::move(name)), source_(std::move(source)), backend_(std::move(backend)), settings_(std::move(settings)), registry_(std::move(registry)) {}

ServedModel::~ServedModel() = default;

template <class Task> bool ServedModel::supports() const { return !registry_->matching<Task>(*make_context(source_, backend_, settings_.load, registry_)).empty(); }

template <class Task> std::unique_ptr<Pipeline<Task>> ServedModel::make() const {
    if (!supports<Task>()) throw ApiError(400, "the model '" + name_ + "' cannot do " + Task::name);
    return pipeline<Task>(source_, backend_, settings_.load, registry_.get());
}

void ServedModel::make_generator() {
    if (text_ || multimodal_) return;
    if (!settings_.cache_dir.empty()) {
        chats_ = SavedChats(settings_.cache_dir, name_).load();
        if (chats_.size() > settings_.cached_chats) chats_.erase(chats_.begin(), chats_.end() - static_cast<std::ptrdiff_t>(settings_.cached_chats));
        for (auto & chat : chats_) chat.used = ++uses_;
    }
    if (supports<ImageTextToText>()) {
        try {
            multimodal_ = make<ImageTextToText>();
            return;
        } catch (const Error & e) { // without the graphs for media, it may still make text
            if (!supports<TextGeneration>()) throw;
            no_media_ = e.what();
        }
    }
    text_ = make<TextGeneration>();
}

std::string ServedModel::load() {
    const Queue::Turn turn(queue_, {});
    if (supports<TextToAudio>()) { // before text, which some of them make on the way
        speaker_ = make<TextToAudio>();
        return TextToAudio::name;
    }
    if (supports<TextGeneration>() || supports<ImageTextToText>()) {
        make_generator();
        return text_ ? TextGeneration::name : ImageTextToText::name;
    }
    if (supports<Decision>()) {
        decision_ = make<Decision>();
        return Decision::name;
    }
    if (supports<AutomaticSpeechRecognition>()) {
        recognizer_ = make<AutomaticSpeechRecognition>();
        return AutomaticSpeechRecognition::name;
    }
    features_ = pipeline<FeatureExtraction>(source_, backend_, settings_.load, registry_.get()); // its error says what the model lacks
    return FeatureExtraction::name;
}

// The chat that the prompt goes on with, or else the one that was not used for the longest time.
CachedChat & ServedModel::chat_for(const std::string & prompt) {
    CachedChat * best   = nullptr;
    size_t       common = 0;
    for (auto & chat : chats_) {
        const size_t most = std::min(chat.text.size(), prompt.size());
        const size_t same = static_cast<size_t>(std::mismatch(chat.text.begin(), chat.text.begin() + static_cast<std::ptrdiff_t>(most), prompt.begin()).first - chat.text.begin());
        // Chats with only the same instructions at the start are not the same chat.
        if (same * 2 >= chat.text.size() && same > common) {
            best   = &chat;
            common = same;
        }
    }
    if (!best && chats_.size() < std::max<size_t>(1, settings_.cached_chats)) {
        chats_.push_back({ {}, std::make_shared<DecoderCache>(settings_.cached_chats > 0), 0, {} });
        best = &chats_.back();
    }
    if (!best) best = &*std::min_element(chats_.begin(), chats_.end(), [](const CachedChat & a, const CachedChat & b) { return a.used < b.used; });
    best->used = ++uses_;
    return *best;
}

TextGeneration::Output ServedModel::run(CachedChat & chat, const ImageTextToText::Input & input, const TextGeneration::Options & options) {
    const auto once = [&](TextGeneration::Options o) {
        o.cache = chat.cache;
        return text_ ? text_->run(input.prompt, o) : multimodal_->run(input, o);
    };
    if (chat.file.empty()) return once(options);
    // What was saved can be of another model that had the same name. Then it starts again without, so nothing may be told before the
    // first token, when it is known.
    chat.file.clear();
    bool                       begun = false;
    std::vector<ResponseEvent> held;
    TextGeneration::Options    first = options;
    const auto                 begin = [&] {
        begun = true;
        for (const auto & event : held) {
            if (!options.on_event(0, event)) return false;
        }
        return true;
    };
    first.on_token = [&](const TextGeneration::Token & token) { return (begun || begin()) && (!options.on_token || options.on_token(token)); };
    if (options.on_event) {
        first.on_event = [&](size_t i, const ResponseEvent & event) {
            if (begun) return options.on_event(i, event);
            held.push_back(event);
            return true;
        };
    }
    try {
        auto out = once(first);
        if (!begun) begin();
        return out;
    } catch (const Error & e) {
        if (begun) throw;
        std::fprintf(stderr, "%s: a saved chat is not used: %s\n", name_.c_str(), e.what());
        chat.cache->clear();
        return once(options);
    }
}

void ServedModel::save_chats() {
    if (settings_.cache_dir.empty()) return;
    const Queue::Turn turn(queue_, {});
    if (!text_ && !multimodal_) return; // nothing was read either
    try {
        SavedChats(settings_.cache_dir, name_).save(chats_);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s: cannot save the chats: %s\n", name_.c_str(), e.what());
    }
}

ServedModel::Generated ServedModel::generate(const ImageTextToText::Input & input, TextGeneration::Options options, const IsCancelled & cancelled) {
    const Queue::Turn turn(queue_, cancelled);
    make_generator();
    if (!multimodal_ && !(input.images.empty() && input.audios.empty())) throw ApiError(400, "the model '" + name_ + "' only reads text" + (no_media_.empty() ? "" : ": " + no_media_));

    const Prompt & prompt   = input.prompt;
    std::string    identity = prompt.text; // other images with the same text are no problem for the cache
    if (prompt.chat_options) identity = prompt.chat_options->tools + prompt.chat_options->variables + identity;
    CachedChat & chat = chat_for(identity);
    const StopWhen stop(cancelled);
    options.stop = stop.token();

    Generated out;
    try {
        out.output = run(chat, input, options);
    } catch (...) {
        chat.cache->clear();
        chat.text.clear();
        throw;
    }
    out.cached_tokens = chat.cache->reused();
    chat.text         = std::move(identity);
    if (!settings_.cached_chats) chat.cache->clear();
    if (out.output.finish == FinishReason::cancelled) throw Cancelled();
    return out;
}

Decision::Output ServedModel::decide(const Decision::Input & input, const IsCancelled & cancelled) {
    const Queue::Turn turn(queue_, cancelled);
    if (!decision_) decision_ = make<Decision>();
    const StopWhen    stop(cancelled);
    Decision::Options options;
    options.stop = stop.token();
    return decision_->run(input, options);
}

FeatureExtraction::Pooling ServedModel::pooling() const {
    using Pooling = FeatureExtraction::Pooling;
    if (settings_.pooling) return *settings_.pooling;
    if (const auto file = source_->find("1_Pooling/config.json")) { // of sentence-transformers
        const Json config = Json::parse(file->text(), nullptr, false);
        const auto is     = [&](const char * key) { return config.is_object() && config.value(key, Json()) == true; };
        if (is("pooling_mode_cls_token")) return Pooling::cls;
        if (is("pooling_mode_lasttoken")) return Pooling::last_token;
    }
    return Pooling::mean;
}

ServedModel::Embeddings ServedModel::embed(const std::vector<std::string> & texts, const IsCancelled & cancelled) {
    const Queue::Turn turn(queue_, cancelled);
    if (!features_) features_ = make<FeatureExtraction>();
    if (!tokenizer_) tokenizer_ = load_tokenizer(*source_);
    FeatureExtraction::Options options;
    options.pooling   = pooling();
    options.normalize = true;
    const StopWhen stop(cancelled);
    options.stop = stop.token();

    Embeddings       out;
    constexpr size_t kBatch = 16;
    for (size_t begin = 0; begin < texts.size(); begin += kBatch) {
        const std::vector<TextInput> batch(texts.begin() + static_cast<std::ptrdiff_t>(begin), texts.begin() + static_cast<std::ptrdiff_t>(std::min(begin + kBatch, texts.size())));
        for (auto & vector : features_->run_batch(batch, options)) out.vectors.push_back(std::move(vector));
        for (const auto & text : batch) {
            const size_t tokens = tokenizer_->encode(text.text).size();
            out.tokens += tokenizer_->max_length() ? std::min(tokens, tokenizer_->max_length()) : tokens;
        }
    }
    return out;
}

int ServedModel::sampling_rate() {
    std::call_once(rate_read_, [&] { rate_ = load_processor(*source_, *registry_)->feature_extractor().sampling_rate(); });
    return rate_;
}

ServedModel::Transcribed ServedModel::transcribe(const std::string & file, AutomaticSpeechRecognition::Options options, const IsCancelled & cancelled) {
    const Queue::Turn turn(queue_, cancelled);
    if (!recognizer_) recognizer_ = make<AutomaticSpeechRecognition>();
    const Audio audio = decode_audio(file, sampling_rate()); // in its turn, as it can be large
    const StopWhen stop(cancelled);
    options.stop = stop.token();
    Transcribed out;
    out.output  = recognizer_->run(audio, options);
    out.seconds = static_cast<double>(audio.samples.size()) / audio.sampling_rate;
    if (out.output.finish == FinishReason::cancelled) throw Cancelled();
    return out;
}

void ServedModel::speak(const std::string & text, const std::string & voice, const std::string & language, TextToAudio::Options options, const std::function<void(Audio)> & part,
                        const IsCancelled & cancelled) {
    const Queue::Turn turn(queue_, cancelled);
    if (!speaker_) speaker_ = make<TextToAudio>();
    if (!voices_) voices_.emplace(*source_, settings_.voices.get());
    choose_voice(*voices_, voice, options, speaker_->speaker_sampling_rate());
    if (const auto * phonemizer = phonemizer_for(settings_.phonemizers, language, voice)) options.phonemize = *phonemizer;
    const StopWhen stop(cancelled);
    options.stop = stop.token();
    for (const auto & sentences : speech_parts(text)) {
        part(speaker_->run(sentences, options));
    }
}

} // namespace transformers::serve
