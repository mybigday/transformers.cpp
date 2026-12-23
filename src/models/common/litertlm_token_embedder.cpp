#include "models/common/litertlm_token_embedder.h"

#include "transformers/error.h"

#include <cstring>
#include <mutex>

namespace transformers {

namespace {

class TokenEmbedder final : public Session {
public:
    TokenEmbedder(std::shared_ptr<Model> model, const std::map<std::string, std::string> & graphs) : model_(std::move(model)) {
        ValueInfo ids;
        ids.name  = "input_ids";
        ids.dtype = DType::i64;
        ids.shape = { 1, -1 };
        inputs_.push_back(ids);
        for (const auto & [name, graph] : graphs) {
            Session &   session = one_token(model_->session(graph));
            const bool  usual   = session.inputs().size() == 1 && session.inputs()[0].dtype == DType::i32 && session.inputs()[0].shape == Shape{ 1, 1 } && !session.outputs().empty();
            const Shape shape   = usual ? session.outputs()[0].shape : Shape();
            if (shape.size() < 3 || shape[0] != 1 || shape[1] != 1) throw Error("the graph '" + graph + "' does not embed one token each time");
            ValueInfo out = session.outputs()[0];
            out.name      = name;
            out.shape[1]  = -1;
            outputs_.push_back(std::move(out));

            Part part;
            part.id      = Tensor(DType::i32, { 1, 1 });
            part.name    = session.outputs()[0].name;
            part.input   = session.inputs()[0].name;
            part.binding = session.bind();
            part.binding->output(part.name, Place::cpu);
            parts_.push_back(std::move(part));
        }
    }

    const std::vector<ValueInfo> & inputs() const override { return inputs_; }
    const std::vector<ValueInfo> & outputs() const override { return outputs_; }

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> &) override {
        const auto it = feeds.find("input_ids");
        if (it == feeds.end()) throw Error("the graph needs the input 'input_ids'");
        const Tensor  ids   = it->second->to_cpu();
        const int64_t count = ids.count();
        if (ids.dtype() != DType::i64 || ids.shape() != Shape{ 1, count }) throw Error("the decoder takes one sequence at a time");
        std::lock_guard<std::mutex> lock(mutex_);
        ValueMap                    out;
        for (size_t p = 0; p < parts_.size(); ++p) {
            Part & part  = parts_[p];
            Shape  shape = outputs_[p].shape;
            shape[1]     = count;
            Tensor       all  = Tensor::uninitialized(outputs_[p].dtype, shape);
            const size_t size = count ? all.bytes() / static_cast<size_t>(count) : 0;
            char * const to   = static_cast<char *>(all.data());
            for (int64_t i = 0; i < count; ++i) {
                const int64_t id = ids.as<int64_t>()[i];
                if (i > 0 && id == ids.as<int64_t>()[i - 1]) { // such as padding
                    std::memcpy(to + static_cast<size_t>(i) * size, to + static_cast<size_t>(i - 1) * size, size);
                    continue;
                }
                part.id.as<int32_t>()[0] = static_cast<int32_t>(id);
                part.binding->input(part.input, make_value(part.id));
                part.binding->run();
                std::memcpy(to + static_cast<size_t>(i) * size, part.binding->value(part.name)->to_cpu().data(), size);
            }
            out[outputs_[p].name] = make_value(std::move(all));
        }
        return out;
    }

private:
    // The files for NPUs have another signature for several tokens.
    Session & one_token(Session & graph) {
        for (const auto & name : graph.signatures()) {
            signatures_.push_back(graph.signature(name));
            const auto & in = signatures_.back()->inputs();
            if (in.size() == 1 && in[0].shape == Shape{ 1, 1 }) return *signatures_.back();
        }
        return graph;
    }

    struct Part {
        Tensor                   id;
        std::string              input, name;
        std::unique_ptr<Binding> binding;
    };

    std::shared_ptr<Model>                model_;
    std::vector<std::shared_ptr<Session>> signatures_;
    std::vector<ValueInfo>                inputs_, outputs_;
    std::vector<Part>      parts_;
    std::mutex             mutex_;
};

} // namespace

std::shared_ptr<Session> make_token_embedder(std::shared_ptr<Model> model, const std::map<std::string, std::string> & graphs) {
    return std::make_shared<TokenEmbedder>(std::move(model), graphs);
}

} // namespace transformers
