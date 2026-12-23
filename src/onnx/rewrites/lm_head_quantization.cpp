#include "onnx/rewrites/lm_head_quantization.h"

#include "math/block_quantize.h"
#include "onnx/external_data.h"
#include "onnx/proto.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace transformers::onnx {

namespace {

constexpr int64_t kBlock = 32;
constexpr int64_t kLeast = 4096; // tokens: smaller outputs are classes

struct Matrix {
    int64_t              type = 0;
    std::vector<int64_t> dims;
    std::optional<Place> place;
};

class Head {
public:
    Head(Reader & in, const Field & graph, const ReadData & read, const std::string & file, std::string & data) : in_(in), read_(read), file_(file), data_(data), root_(graph) {
        each(in, graph.body, graph.end, [&](const Field & f) {
            if (f.wire != 2) return;
            if (f.number == 5) weights_[name_of(f)] = f;
            if (f.number == 11) inputs_.insert(read_info(in, f).name);
        });
    }

    std::optional<std::string> run() {
        const auto edited = graph(root_, "logits", 0);
        if (!edited) return std::nullopt;
        std::set<std::string> read = inputs_;
        const auto            blob = memory_blob(edited->data(), edited->size());
        Reader                in(*blob);
        graph_reads(in, Field{ 7, 2, 0, 0, in.size(), 0 }, read);
        std::string out;
        each(in, 0, in.size(), [&](const Field & f) {
            if (f.number == 5 && f.wire == 2) {
                std::string name;
                each(in, f.body, f.end, [&](const Field & v) {
                    if (v.number == 8 && v.wire == 2) name = text_of(in, v);
                });
                if (rounded_.count(name) && !read.count(name)) return;
            }
            in.append(f.start, f.end - f.start, out);
        });
        for (const auto & t : tensors_) {
            if (read.count(t.first)) put_bytes(out, 5, t.second);
        }
        return out;
    }

private:
    struct Rounded {
        std::string prefix;
        int64_t     rows = 0, columns = 0;
    };

    struct Node {
        Field       field;
        Operator    op;
        std::string bytes; // when it is not as in the model
    };

    std::string name_of(const Field & tensor) {
        std::string name;
        each(in_, tensor.body, tensor.end, [&](const Field & f) {
            if (f.number == 8 && f.wire == 2) name = text_of(in_, f);
        });
        return name;
    }

    // Changes the product that `output` comes from.
    std::optional<std::string> graph(const Field & message, const std::string & output, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        std::vector<Node>             nodes;
        std::map<std::string, size_t> makers;
        std::set<std::string>         own, outputs; // names that hide those of the main graph
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.wire != 2) return;
            if (f.number == 1) {
                nodes.push_back({ f, read_operator(in_, f), "" });
                for (const auto & o : nodes.back().op.outputs) makers[o] = nodes.size() - 1;
            }
            if (f.number == 5 && depth > 0) own.insert(name_of(f));
            if (f.number == 12) outputs.insert(read_info(in_, f).name);
        });

        // Between the product and the logits can be a bias, a limit, or a cast.
        static const std::set<std::string> between{ "Add", "Cast", "Div", "Identity", "Mul", "Reshape", "Tanh" };
        std::string                        name = output;
        bool                               done = false;
        for (int step = 0; step < 16 && !done; ++step) {
            const auto it = makers.find(name);
            if (it == makers.end()) return std::nullopt;
            Node & node = nodes[it->second];
            if (node.op.type == "If") {
                const auto at = std::find(node.op.outputs.begin(), node.op.outputs.end(), name) - node.op.outputs.begin();
                if (!branches(node, static_cast<size_t>(at), depth)) return std::nullopt;
                done = true;
            } else if (node.op.type == "MatMul") {
                if (!product(node, nodes, makers, own)) return std::nullopt;
                done = true;
            } else if (between.count(node.op.type)) {
                const auto next = std::find_if(node.op.inputs.begin(), node.op.inputs.end(), [&](const std::string & i) {
                    const auto m = makers.find(i);
                    return m != makers.end() && nodes[m->second].op.type != "Constant";
                });
                if (next == node.op.inputs.end()) return std::nullopt;
                name = *next;
            } else {
                return std::nullopt;
            }
        }
        if (!done) return std::nullopt;

        // The transposition of the old weights can be for nobody now.
        std::set<std::string> read = outputs;
        for (const auto & n : nodes) {
            read.insert(n.op.inputs.begin(), n.op.inputs.end());
            for (const auto & a : n.op.attributes) {
                if (a.graph) graph_reads(in_, *a.graph, read);
            }
        }
        std::string out;
        for (const auto & n : nodes) {
            const bool turns = n.op.type == "Transpose" && !n.op.inputs.empty() && rounded_.count(n.op.inputs[0]);
            if (turns && std::none_of(n.op.outputs.begin(), n.op.outputs.end(), [&](const std::string & o) { return read.count(o) > 0; })) continue;
            if (n.bytes.empty()) in_.append(n.field.start, n.field.end - n.field.start, out);
            else put_bytes(out, 1, n.bytes);
        }
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number != 1) in_.append(f.start, f.end - f.start, out);
        });
        return out;
    }

    bool branches(Node & node, size_t output, int depth) {
        std::string out;
        bool        changed = false;
        each(in_, node.field.body, node.field.end, [&](const Field & f) {
            if (f.number != 5 || f.wire != 2) return in_.append(f.start, f.end - f.start, out);
            std::string attribute;
            each(in_, f.body, f.end, [&](const Field & v) {
                if (v.number == 6 && v.wire == 2) {
                    std::vector<std::string> names;
                    each(in_, v.body, v.end, [&](const Field & g) {
                        if (g.number == 12 && g.wire == 2) names.push_back(read_info(in_, g).name);
                    });
                    if (output < names.size()) {
                        if (const auto edited = graph(v, names[output], depth + 1)) {
                            changed = true;
                            return put_bytes(attribute, 6, *edited);
                        }
                    }
                }
                in_.append(v.start, v.end - v.start, attribute);
            });
            put_bytes(out, 5, attribute);
        });
        if (changed) node.bytes = std::move(out);
        return changed;
    }

    bool product(Node & node, std::vector<Node> & nodes, const std::map<std::string, size_t> & makers, const std::set<std::string> & own) {
        if (node.op.inputs.size() != 2 || node.op.outputs.size() != 1) return false;
        std::string weight = node.op.inputs[1];
        bool        turned = false; // in the model, so that the rows are the tokens, as for the embeddings
        if (const auto it = makers.find(weight); it != makers.end()) {
            const Operator &  t    = nodes[it->second].op;
            const Attribute * perm = t.attribute("perm");
            if (t.type != "Transpose" || t.inputs.size() != 1 || (perm && perm->integers != std::vector<int64_t>{ 1, 0 })) return false;
            weight = t.inputs[0];
            turned = true;
        }
        if (own.count(weight) || makers.count(weight)) return false;
        const Rounded * w = rounded(weight, turned);
        if (!w) return false;

        std::string attributes;
        put_integer(attributes, "K", w->columns);
        put_integer(attributes, "N", w->rows);
        put_integer(attributes, "bits", 8);
        put_integer(attributes, "block_size", kBlock);
        put_integer(attributes, "accuracy_level", 4); // ONNX Runtime has fast code for 8 bits only with this one
        replace(node, "MatMulNBits", { node.op.inputs[0], w->prefix + "blocks", w->prefix + "scales", w->prefix + "zeros" }, attributes);
        if (!turned || w->columns % kBlock != 0) return true;
        for (Node & n : nodes) {
            const Attribute * axis = n.op.attribute("axis");
            if (n.op.type != "Gather" || n.op.inputs.size() != 2 || n.op.outputs.size() != 1 || n.op.inputs[0] != weight || (axis && axis->integer != 0)) continue;
            attributes.clear();
            put_integer(attributes, "bits", 8);
            put_integer(attributes, "block_size", kBlock);
            put_integer(attributes, "gather_axis", 0);
            put_integer(attributes, "quantize_axis", 1);
            replace(n, "GatherBlockQuantized", { w->prefix + "rows", n.op.inputs[1], w->prefix + "scales", w->prefix + "zeros" }, attributes);
        }
        return true;
    }

    static void replace(Node & node, const char * type, std::vector<std::string> inputs, const std::string & attributes) {
        node.op.type   = type;
        node.op.inputs = std::move(inputs);
        node.op.attributes.clear();
        node.bytes.clear();
        for (const auto & i : node.op.inputs) put_bytes(node.bytes, 1, i);
        put_bytes(node.bytes, 2, node.op.outputs[0]);
        put_bytes(node.bytes, 3, "tfcpp/" + std::string(type) + "/" + node.op.outputs[0]);
        put_bytes(node.bytes, 4, type);
        node.bytes += attributes;
        put_bytes(node.bytes, 7, "com.microsoft");
    }

    // The weights in blocks, one row for each token. Null when they are not large float ones in the main graph.
    const Rounded * rounded(const std::string & name, bool turned) {
        if (const auto it = rounded_.find(name); it != rounded_.end()) return it->second.second == turned ? &it->second.first : nullptr;
        const auto it = weights_.find(name);
        if (it == weights_.end() || inputs_.count(name)) return nullptr;
        Matrix m;
        each(in_, it->second.body, it->second.end, [&](const Field & f) {
            if (f.number == 1) read_integers(in_, f, m.dims);
            if (f.number == 2 && f.wire == 0) m.type = static_cast<int64_t>(f.value);
        });
        m.place = external_place(in_, it->second);
        if (m.type != 1 || !m.place || m.dims.size() != 2) return nullptr;
        const int64_t rows = m.dims[turned ? 0 : 1], columns = m.dims[turned ? 1 : 0];
        if (columns < 1 || rows < kLeast || rows <= columns || rows > INT32_MAX) return nullptr;

        const size_t   n = static_cast<size_t>(rows), k = static_cast<size_t>(columns), block = static_cast<size_t>(kBlock), blocks = (k + block - 1) / block;
        const uint64_t size = static_cast<uint64_t>(rows) * static_cast<uint64_t>(columns) * 4;
        if (m.place->length && *m.place->length != size) fail("the size of '" + name + "' is not that of its shape");

        std::string    last;
        read_(m.place->location, m.place->offset + size - 1, 1, last); // throws before much memory is taken when it is not there

        const size_t at       = data_.size();
        const size_t scales   = n * blocks * block; // from `at`; all are multiples of 32 or of 4
        const size_t zeros    = scales + n * blocks * 4;
        const size_t kTogether = 256;
        data_.resize(at + zeros, 0);
        data_.append(n * blocks, static_cast<char>(128));
        std::vector<float> floats(kTogether * k), row_scales(blocks);
        std::string        bytes;
        if (!turned) read_(m.place->location, m.place->offset, size, bytes);
        for (size_t first = 0; first < n; first += kTogether) {
            const size_t count = std::min(kTogether, n - first);
            if (turned) {
                bytes.clear();
                read_(m.place->location, m.place->offset + first * k * 4, count * k * 4, bytes);
                std::memcpy(floats.data(), bytes.data(), count * k * 4);
            } else {
                for (size_t c = 0; c < k; ++c) {
                    for (size_t r = 0; r < count; ++r) std::memcpy(&floats[r * k + c], &bytes[(c * n + first + r) * 4], 4);
                }
            }
            for (size_t r = 0; r < count; ++r) {
                math::quantize_blocks(&floats[r * k], k, block, reinterpret_cast<uint8_t *>(&data_[at + (first + r) * blocks * block]), row_scales.data());
                std::memcpy(&data_[at + scales + (first + r) * blocks * 4], row_scales.data(), blocks * 4);
            }
        }

        const std::string prefix = "tfcpp/head/" + std::to_string(rounded_.size()) + "/";
        const int64_t     b      = static_cast<int64_t>(blocks);
        tensor(prefix + "blocks", 2, { rows, b, kBlock }, at, scales);
        tensor(prefix + "rows", 2, { rows, b * kBlock }, at, scales); // the same bytes
        tensor(prefix + "scales", 1, { rows, b }, at + scales, zeros - scales);
        tensor(prefix + "zeros", 2, { rows, b }, at + zeros, n * blocks);
        return &rounded_.emplace(name, std::make_pair(Rounded{ prefix, rows, columns }, turned)).first->second.first;
    }

    void tensor(const std::string & name, uint64_t type, const std::vector<int64_t> & dims, size_t offset, size_t size) {
        std::string t;
        for (const auto d : dims) {
            put_varint(t, 1 << 3);
            put_varint(t, static_cast<uint64_t>(d));
        }
        put_varint(t, 2 << 3);
        put_varint(t, type);
        put_bytes(t, 8, name);
        put_entry(t, 13, "location", file_);
        put_entry(t, 13, "offset", std::to_string(offset));
        put_entry(t, 13, "length", std::to_string(size));
        put_varint(t, 14 << 3);
        put_varint(t, 1);
        tensors_.emplace_back(name, std::move(t));
    }

    Reader &                                         in_;
    const ReadData &                                 read_;
    const std::string &                              file_;
    std::string &                                    data_;
    const Field                                      root_;
    std::map<std::string, Field>                     weights_;
    std::set<std::string>                            inputs_;
    std::map<std::string, std::pair<Rounded, bool>>  rounded_;
    std::vector<std::pair<std::string, std::string>> tensors_;
};

// Whether the graph, or one inside of it, has weights of 4 or 8 bits
bool has_blocks(Reader & in, const Field & graph, int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    bool found = false;
    each(in, graph.body, graph.end, [&](const Field & f) {
        if (found || f.number != 1 || f.wire != 2) return;
        const Operator n = read_operator(in, f);
        found            = n.type == "MatMulNBits";
        for (const auto & a : n.attributes) found = found || (a.graph && has_blocks(in, *a.graph, depth + 1));
    });
    return found;
}

} // namespace

std::optional<std::string> quantize_head(const Blob & model, const ReadData & read, const std::string & file, std::string & data) {
    Reader      in(model);
    std::string out;
    bool        changed = false;
    each(in, 0, in.size(), [&](const Field & f) {
        if (f.number == 7 && f.wire == 2 && !changed && has_blocks(in, f, 0)) {
            if (const auto graph = Head(in, f, read, file, data).run()) {
                changed = true;
                return put_bytes(out, 7, *graph);
            }
        }
        in.append(f.start, f.end - f.start, out);
    });
    if (!changed) return std::nullopt;
    return out;
}

} // namespace transformers::onnx
