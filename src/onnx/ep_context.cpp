#include "onnx/ep_context.h"

#include "onnx/proto.h"

namespace transformers::onnx {

namespace {

std::string name_of(Reader & in, const Field & message) {
    for (uint64_t pos = message.body; pos < message.end;) {
        const Field f = read_field(in, pos, message.end);
        pos           = f.end;
        if (f.number == 1 && f.wire == 2) return in.string(f.body, f.end - f.body);
    }
    return {};
}

struct Context {
    bool        is_context = false, embedded = true;
    std::string file;
};

Context read_context(Reader & in, const Field & node) {
    Context out;
    for (uint64_t pos = node.body; pos < node.end;) {
        const Field f = read_field(in, pos, node.end);
        pos           = f.end;
        if (f.wire != 2) continue;
        if (f.number == 4) out.is_context = in.string(f.body, f.end - f.body) == "EPContext";
        if (f.number != 5) continue;
        const std::string name = name_of(in, f);
        for (uint64_t p = f.body; p < f.end;) {
            const Field a = read_field(in, p, f.end);
            p             = a.end;
            if (name == "embed_mode" && a.number == 3 && a.wire == 0) out.embedded = a.value != 0;
            // Longer ones are not names, but what was compiled.
            if (name == "ep_cache_context" && a.number == 4 && a.wire == 2 && a.end - a.body < 4096) out.file = in.string(a.body, a.end - a.body);
        }
    }
    return out;
}

// Changes what the nodes with a file have for ep_cache_context and embed_mode.
std::string replace_contexts(const Blob & model, bool embed, const std::function<void(const std::string &, std::string &)> & append) {
    Reader     in(model);
    const auto copy = [&](const Field & f, std::string & out) { in.append(f.start, f.end - f.start, out); };
    std::string out;
    each(in, 0, in.size(), [&](const Field & f) {
        if (f.number != 7 || f.wire != 2) return copy(f, out);
        std::string graph;
        each(in, f.body, f.end, [&](const Field & n) {
            const Context context = n.number == 1 && n.wire == 2 ? read_context(in, n) : Context();
            if (!context.is_context || context.embedded || context.file.empty()) return copy(n, graph);
            std::string node;
            each(in, n.body, n.end, [&](const Field & a) {
                const std::string name = a.number == 5 && a.wire == 2 ? name_of(in, a) : std::string();
                if (name != "embed_mode" && name != "ep_cache_context") copy(a, node);
            });
            std::string content, attribute;
            append(context.file, content);
            put_bytes(attribute, 1, "ep_cache_context");
            put_bytes(attribute, 4, content);
            put_varint(attribute, 20 << 3); // type: STRING
            put_varint(attribute, 3);
            put_bytes(node, 5, attribute);
            attribute.clear();
            put_bytes(attribute, 1, "embed_mode");
            put_varint(attribute, 3 << 3);
            put_varint(attribute, embed);
            put_varint(attribute, 20 << 3); // type: INT
            put_varint(attribute, 2);
            put_bytes(node, 5, attribute);
            put_bytes(graph, 1, node);
        });
        put_bytes(out, 7, graph);
    });
    return out;
}

} // namespace

std::set<std::string> context_files(const Blob & model) {
    Reader                in(model);
    std::set<std::string> out;
    for (uint64_t pos = 0; pos < in.size();) {
        const Field f = read_field(in, pos, in.size());
        pos           = f.end;
        if (f.number != 7 || f.wire != 2) continue;
        for (uint64_t p = f.body; p < f.end;) {
            const Field node = read_field(in, p, f.end);
            p                = node.end;
            if (node.number != 1 || node.wire != 2) continue;
            const Context context = read_context(in, node);
            if (context.is_context && !context.embedded && !context.file.empty()) out.insert(context.file);
        }
    }
    return out;
}

std::string embed_contexts(const Blob & model, const std::function<void(const std::string &, std::string &)> & append) {
    return replace_contexts(model, true, append);
}

std::string rename_contexts(const Blob & model, const std::function<std::string(const std::string &)> & name_of) {
    return replace_contexts(model, false, [&](const std::string & file, std::string & out) { out = name_of(file); });
}

} // namespace transformers::onnx
