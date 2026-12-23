#include "onnx/rewrites/matmul_accuracy_level.h"

#include "onnx/proto.h"

#include <algorithm>

namespace transformers::onnx {

namespace {

class Rewriter {
public:
    Rewriter(Reader & in, int level) : in_(in), level_(level) {}

    std::string graph(const Field & message, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        std::string out;
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number == 1 && f.wire == 2) node(f, depth, out);
            else in_.append(f.start, f.end - f.start, out);
        });
        return out;
    }

    bool changed() const { return changed_; }

private:
    void node(const Field & f, int depth, std::string & out) {
        const Operator    node    = read_operator(in_, f);
        const Attribute * level   = node.attribute("accuracy_level");
        const bool        product = node.type == "MatMulNBits" && !(level && level->integer);
        const bool        nested  = std::any_of(node.attributes.begin(), node.attributes.end(), [](const Attribute & a) { return a.graph.has_value(); });
        if (!product && !nested) return in_.append(f.start, f.end - f.start, out);

        std::string edited;
        each(in_, f.body, f.end, [&](const Field & a) {
            if (a.number != 5 || a.wire != 2) return in_.append(a.start, a.end - a.start, edited);
            std::string attribute, name;
            each(in_, a.body, a.end, [&](const Field & v) {
                if (v.number == 1 && v.wire == 2) name = text_of(in_, v);
                if (v.number == 6 && v.wire == 2) put_bytes(attribute, 6, graph(v, depth + 1));
                else in_.append(v.start, v.end - v.start, attribute);
            });
            if (!(product && name == "accuracy_level")) put_bytes(edited, 5, attribute);
        });
        if (product) {
            put_integer(edited, "accuracy_level", level_);
            changed_ = true;
        }
        put_bytes(out, 1, edited);
    }

    Reader & in_;
    int      level_;
    bool     changed_ = false;
};

} // namespace

std::optional<std::string> set_accuracy_level(const Blob & model, int level) {
    if (!level) return std::nullopt;
    Reader      in(model);
    Rewriter    rewriter(in, level);
    std::string out;
    each(in, 0, in.size(), [&](const Field & f) {
        if (f.number == 7 && f.wire == 2) put_bytes(out, 7, rewriter.graph(f, 0));
        else in.append(f.start, f.end - f.start, out);
    });
    if (!rewriter.changed()) return std::nullopt;
    return out;
}

} // namespace transformers::onnx
