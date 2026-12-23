#include "core/register.h"
#include "transformers/models.h"

#include <algorithm>
#include <cmath>
#include <optional>

namespace transformers {

namespace {

using Segment = VoiceActivityDetection::Segment;
using Options = VoiceActivityDetection::Options;

size_t frames_in(double seconds, double frame) { return static_cast<size_t>(std::ceil(std::max(seconds, 0.0) / frame - 1e-9)); }

// Finds speech in the probabilities, one after another. Whole recordings and streams use the same.
class SpeechFinder {
public:
    struct Range {
        size_t begin, end; // frames; the second is past the end
    };

    SpeechFinder(double frame, const Options & options) : frame_(frame) { set_options(options); }

    void set_options(const Options & options) {
        threshold_   = options.threshold;
        min_speech_  = std::max<size_t>(frames_in(options.min_speech_duration, frame_), 1);
        max_speech_  = std::max<size_t>(frames_in(options.max_speech_duration, frame_), 1);
        min_silence_ = std::max<size_t>(frames_in(options.min_silence_duration, frame_), 1);
    }

    // The next frame; returns speech that ends with it.
    std::optional<Range> push(float probability) {
        const size_t i = count_++;
        if (probability >= threshold_) {
            if (!spoken_) begin_ = i;
            silence_ = 0;
            if (++spoken_ < max_speech_) return std::nullopt;
            const auto out = end(true);
            goes_on_       = true;
            return out;
        }
        if (!spoken_) goes_on_ = false;
        if (spoken_ && ++silence_ >= min_silence_) return end(speaking());
        return std::nullopt;
    }

    std::optional<Range> finish() { return end(speaking()); }

    bool   speaking() const { return spoken_ >= min_speech_ || (spoken_ && goes_on_); } // for long enough
    size_t pending() const { return spoken_ ? count_ - begin_ : 0; } // frames since the speech began

private:
    std::optional<Range> end(bool valid) {
        const Range out{ begin_, count_ - silence_ };
        spoken_ = silence_ = 0;
        goes_on_ = false;
        return valid ? std::optional<Range>(out) : std::nullopt;
    }

    double frame_;
    float  threshold_ = 0;
    size_t min_speech_ = 0, max_speech_ = 0, min_silence_ = 0;
    size_t count_ = 0, begin_ = 0, spoken_ = 0, silence_ = 0;
    bool   goes_on_ = false; // speech that was divided because it is long: the rest of it can be short
};

std::vector<Segment> segments_of(const std::vector<float> & probabilities, double frame, const Options & options) {
    SpeechFinder                     finder(frame, options);
    std::vector<SpeechFinder::Range> found;
    for (const float p : probabilities) {
        if (const auto range = finder.push(p)) found.push_back(*range);
    }
    if (const auto range = finder.finish()) found.push_back(*range);

    // Two that are close to each other meet halfway.
    const double         pad = static_cast<double>(frames_in(options.speech_pad, frame)) * frame, end = static_cast<double>(probabilities.size()) * frame;
    std::vector<Segment> out;
    for (size_t i = 0; i < found.size(); ++i) {
        const auto   at     = [&](size_t f) { return static_cast<double>(f) * frame; };
        const double before = i ? std::min(pad, at(found[i].begin - found[i - 1].end) / 2) : pad;
        const double after  = i + 1 < found.size() ? std::min(pad, at(found[i + 1].begin - found[i].end) / 2) : pad;
        out.push_back({ std::max(at(found[i].begin) - before, 0.0), std::min(at(found[i].end) + after, end) });
    }
    return out;
}

class SpeechStream final : public VoiceActivityDetection::Stream {
public:
    SpeechStream(std::shared_ptr<const VoiceActivityModel> model, int sampling_rate, const Options & options)
        : model_(std::move(model)), rate_(sampling_rate), options_(options), stream_(model_->stream(sampling_rate)), frame_(model_->frame_length(sampling_rate)), finder_(seconds(frame_), options) {}

    using Stream::push;
    std::vector<Event> push(const float * samples, size_t count) override {
        const auto probabilities = stream_->push(samples, count);
        rest_.insert(rest_.end(), samples, samples + count);
        std::vector<Event> out;
        for (size_t i = 0; i < probabilities.size(); ++i) add(probabilities[i], rest_.data() + i * frame_, frame_, out);
        rest_.erase(rest_.begin(), rest_.begin() + static_cast<std::ptrdiff_t>(probabilities.size() * frame_));
        return out;
    }

    std::vector<Event> finish() override {
        std::vector<Event> out;
        if (!rest_.empty()) {
            const std::vector<float> zeros(frame_ - rest_.size());
            const auto               probabilities = stream_->push(zeros.data(), zeros.size());
            add(probabilities.at(0), rest_.data(), rest_.size(), out);
        }
        const bool speaking = speaking_;
        if (const auto range = finder_.finish(); range && speaking) end(*range, out);
        reset();
        return out;
    }

    void reset() override {
        stream_ = model_->stream(rate_);
        finder_ = SpeechFinder(seconds(frame_), options_);
        rest_.clear();
        held_.clear();
        seen_        = 0;
        speaking_    = false;
        probability_ = 0;
    }

    void set_options(const Options & options) override {
        options_ = options;
        finder_.set_options(options);
    }

    bool   speaking() const override { return speaking_; }
    double time() const override { return seconds(seen_); }
    float  probability() const override { return probability_; }

private:
    double seconds(size_t samples) const { return static_cast<double>(samples) / rate_; }
    size_t pad() const { return frames_in(options_.speech_pad, seconds(frame_)) * frame_; }

    void add(float probability, const float * samples, size_t count, std::vector<Event> & out) {
        probability_ = probability;
        seen_ += count;
        held_.insert(held_.end(), samples, samples + count);
        const auto range = finder_.push(probability);
        if (!speaking_ && (range || finder_.speaking())) {
            speaking_ = true;
            start_    = seconds(seen_ - held_.size());
            give(Event::Type::start, out);
        } else if (speaking_) {
            give(Event::Type::speech, out);
        } else {
            const size_t keep = std::min(finder_.pending() * frame_ + pad(), held_.size());
            held_.erase(held_.begin(), held_.end() - static_cast<std::ptrdiff_t>(keep));
        }
        if (range) end(*range, out);
    }

    void give(Event::Type type, std::vector<Event> & out) {
        const double now = seconds(seen_);
        const double from = seconds(seen_ - held_.size());
        out.push_back({ type, probability_, std::move(held_), { from, now } });
        held_.clear();
    }

    void end(const SpeechFinder::Range & range, std::vector<Event> & out) {
        out.push_back({ Event::Type::end, probability_, {}, { start_, std::min(seconds(range.end * frame_ + pad()), seconds(seen_)) } });
        speaking_ = false;
    }

    std::shared_ptr<const VoiceActivityModel>   model_;
    int                                         rate_;
    Options                                     options_;
    std::unique_ptr<VoiceActivityModel::Stream> stream_;
    size_t                                      frame_;
    SpeechFinder                                finder_;
    std::vector<float>                          rest_; // less than a frame, between calls
    std::vector<float>                          held_; // since the last event, but only what `start` would need
    size_t                                      seen_        = 0;
    double                                      start_       = 0;
    bool                                        speaking_    = false;
    float                                       probability_ = 0;
};

class VoiceActivityDetector final : public Pipeline<VoiceActivityDetection> {
public:
    explicit VoiceActivityDetector(ModelContext & context) : model_(context.load<VoiceActivityModel>()) {}

    std::vector<Output> run_batch(const std::vector<Audio> & inputs, const Options & options) override {
        std::vector<Output> out;
        for (const auto & audio : inputs) {
            Output one;
            one.probabilities = model_->stream(audio.sampling_rate)->push(audio.samples.data(), audio.samples.size());
            one.frame_length  = static_cast<double>(model_->frame_length(audio.sampling_rate)) / audio.sampling_rate;
            one.segments      = segments_of(one.probabilities, one.frame_length, options);
            out.push_back(std::move(one));
        }
        return out;
    }

    std::unique_ptr<VoiceActivityDetection::Stream> stream(int sampling_rate, const Options & options) override { return std::make_unique<SpeechStream>(model_, sampling_rate, options); }

private:
    std::shared_ptr<VoiceActivityModel> model_;
};

} // namespace

std::vector<VoiceActivityDetection::Stream::Event> VoiceActivityDetection::Stream::push(const int16_t * samples, size_t count) {
    std::vector<float> floats(count);
    for (size_t i = 0; i < count; ++i) floats[i] = static_cast<float>(samples[i]) / 32768.0f;
    return push(floats.data(), count);
}

TFCPP_REGISTER(voice_activity_detection) {
    registry.add<VoiceActivityDetection>({
        VoiceActivityModel::name,
        [](const ModelContext & c) { return c.supports<VoiceActivityModel>(); },
        [](ModelContext & c) { return std::make_unique<VoiceActivityDetector>(c); },
    });
}

} // namespace transformers
