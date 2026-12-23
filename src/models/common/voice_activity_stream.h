#pragma once

#include "transformers/error.h"
#include "transformers/models.h"

namespace transformers {

// The graph of a model that is so small that a second thread only costs time
inline std::shared_ptr<Model> frame_model(ModelContext & context) {
    SessionOptions session = context.options().session;
    if (!session.intra_op_threads) session.intra_op_threads = 1;
    return context.model({ { "model", "model" } }, session);
}

// Collects audio until there are whole frames. The model sees each with `context` samples before it, which are zeros at first.
class FrameStream : public VoiceActivityModel::Stream {
public:
    FrameStream(size_t frame, size_t context) : frame_(frame), context_(context), samples_(context) {
        if (!frame) throw Error("the frames of the model have no length");
    }

    std::vector<float> push(const float * samples, size_t count) final {
        samples_.insert(samples_.end(), samples, samples + count);
        const size_t       frames = (samples_.size() - context_) / frame_;
        std::vector<float> out;
        if (frames) out = run(samples_.data(), frames);
        samples_.erase(samples_.begin(), samples_.begin() + static_cast<std::ptrdiff_t>(frames * frame_));
        return out;
    }

protected:
    // `samples` has the context and then the frames.
    virtual std::vector<float> run(const float * samples, size_t frames) = 0;

    size_t frame_, context_;

    // Zeros for an input that is the memory of the model
    static ValuePtr empty_state(const Session & graph, const char * name) {
        for (const auto & in : graph.inputs()) {
            if (in.name != name) continue;
            Shape shape = in.shape;
            for (auto & d : shape) d = std::max<int64_t>(d, 1); // one audio
            return make_value(Tensor(in.dtype, std::move(shape)));
        }
        throw Error(std::string("the model has no input '") + name + "'");
    }

private:
    std::vector<float> samples_;
};

} // namespace transformers
