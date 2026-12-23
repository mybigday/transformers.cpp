#include "onnx/external_data.h"

#include <algorithm>
#include <filesystem>
#include <vector>

namespace transformers::onnx {

namespace {

uint64_t parse_u64(const std::string & s, size_t & pos) {
    uint64_t v     = 0;
    size_t   first = pos;
    for (; pos < s.size() && s[pos] >= '0' && s[pos] <= '9'; ++pos) {
        const uint64_t d = static_cast<uint64_t>(s[pos] - '0');
        if (v > (UINT64_MAX - d) / 10) fail("number is too large");
        v = v * 10 + d;
    }
    if (pos == first) fail("expected a number in external data, got '" + s + "'");
    return v;
}

uint64_t parse_u64(const std::string & s) {
    size_t         pos = 0;
    const uint64_t v   = parse_u64(s, pos);
    if (pos != s.size()) fail("expected a number in external data, got '" + s + "'");
    return v;
}

uint64_t add(uint64_t a, uint64_t b) {
    if (a > UINT64_MAX - b) fail("offset overflow");
    return a + b;
}

// "<kernel>|<offset>;<length>;<checksum>[|<offset>;<length>;<checksum>...]" -- the blobs that ONNX Runtime saved pre-packed.
std::string move_prepacked(const std::string & value, const Target & target) {
    size_t bar = value.find('|');
    if (bar == std::string::npos) fail("bad pre-packed weights entry");
    std::string out = value.substr(0, bar);
    while (bar < value.size()) {
        size_t pos = bar + 1;
        out += '|';
        if (pos < value.size()) {
            const uint64_t offset = parse_u64(value, pos);
            if (pos >= value.size() || value[pos] != ';') fail("bad pre-packed weights entry");
            const uint64_t length = parse_u64(value, ++pos);
            if (offset > target.size || length > target.size - offset) fail("pre-packed weights are out of bounds");
            out += std::to_string(add(offset, target.offset)) + ';' + std::to_string(length);
        }
        bar = std::min(value.find('|', pos), value.size());
        out.append(value, pos, bar - pos);
    }
    return out;
}

// The messages that can contain tensors, and the fields through which they do.
enum class Message { model, graph, node, attribute, function, sparse, tensor, initializer };

// The type of the submessage in `field`, or false for a field that is copied as is.
bool child_of(Message message, uint32_t field, Message & child) {
    const auto is = [&](Message m) {
        child = m;
        return true;
    };
    switch (message) {
        case Message::model:
            if (field == 7) return is(Message::graph);
            if (field == 25) return is(Message::function);
            return false;
        case Message::graph:
            if (field == 1) return is(Message::node);
            if (field == 5) return is(Message::initializer);
            if (field == 15) return is(Message::sparse);
            return false;
        case Message::function:
            if (field == 7) return is(Message::node);
            if (field == 11) return is(Message::attribute);
            return false;
        case Message::node: return field == 5 && is(Message::attribute);
        case Message::attribute:
            if (field == 5 || field == 10) return is(Message::tensor);
            if (field == 6 || field == 11) return is(Message::graph);
            if (field == 22 || field == 23) return is(Message::sparse);
            return false;
        case Message::sparse: return (field == 1 || field == 2) && is(Message::tensor);
        default: return false;
    }
}

struct TensorFields {
    bool                                             external = false;
    std::optional<Field>                             raw;
    std::vector<std::pair<std::string, std::string>> entries;
};

TensorFields read_tensor(Reader & in, uint64_t pos, uint64_t end) {
    TensorFields t;
    while (pos < end) {
        const Field f = read_field(in, pos, end);
        pos           = f.end;
        if (f.number == 14 && f.wire == 0) t.external = f.value == 1;
        if (f.number == 9 && f.wire == 2) t.raw = f;
        if (f.number == 13 && f.wire == 2) {
            std::pair<std::string, std::string> entry;
            for (uint64_t p = f.body; p < f.end;) {
                const Field e = read_field(in, p, f.end);
                p             = e.end;
                if (e.wire != 2) continue;
                if (e.number == 1) entry.first = in.string(e.body, e.end - e.body);
                if (e.number == 2) entry.second = in.string(e.body, e.end - e.body);
            }
            t.entries.push_back(std::move(entry));
        }
    }
    return t;
}

const std::string * entry_value(const TensorFields & t, const char * key) {
    for (const auto & [k, v] : t.entries) {
        if (k == key) return &v;
    }
    return nullptr;
}

std::optional<Place> place_of(const TensorFields & t) {
    if (!t.external) return std::nullopt;
    const std::string * location = entry_value(t, "location");
    if (!location) fail("external tensor without a location");
    Place        out{ *location, 0, std::nullopt };
    const auto * offset = entry_value(t, "offset");
    const auto * length = entry_value(t, "length");
    if (offset && !offset->empty()) out.offset = parse_u64(*offset);
    if (length && !length->empty()) out.length = parse_u64(*length);
    return out;
}

class Rewriter {
public:
    Rewriter(Reader & in, const RewriteOptions & options, Rewritten & result) : in_(in), options_(options), result_(result) {}

    std::string message(Message type, uint64_t pos, uint64_t end, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        if (type == Message::tensor || type == Message::initializer) {
            // The path to an initializer of the main graph is model, graph, initializer.
            return tensor(type, pos, end, options_.read_nested && !(type == Message::initializer && depth == 2));
        }
        std::string out;
        while (pos < end) {
            const Field f = read_field(in_, pos, end);
            Message     child;
            if (f.wire == 2 && child_of(type, f.number, child)) {
                put_bytes(out, f.number, message(child, f.body, f.end, depth + 1));
            } else {
                in_.append(f.start, f.end - f.start, out);
            }
            pos = f.end;
        }
        return out;
    }

private:
    std::string tensor(Message type, uint64_t pos, uint64_t end, bool keep_inline) {
        const TensorFields t = read_tensor(in_, pos, end);
        std::string        out;

        if (const auto place = place_of(t)) {
            const auto & [location, at, length] = *place;
            if (keep_inline) {
                std::string bytes;
                options_.read_nested(location, at, length, bytes);
                copy_except(pos, end, { 9, 13, 14 }, out);
                put_bytes(out, 9, bytes);
                return out;
            }
            if (options_.move) {
                const Place to = options_.move(*place);
                copy_except(pos, end, { 13 }, out);
                put_place(out, to.location, to.offset, to.length.value());
                ++result_.external_moved;
                return out;
            }
            const Target target = options_.external(location);
            if (at > target.size || (length && *length > target.size - at)) {
                throw Error("external data '" + location + "' is too short for the model that refers to it");
            }
            copy_except(pos, end, { 13 }, out);
            put_entry(out, 13, "location", target.location);
            put_entry(out, 13, "offset", std::to_string(add(at, target.offset)));
            for (const auto & [key, value] : t.entries) {
                if (key == "location" || key == "offset") continue;
                put_entry(out, 13, key, key.rfind("prepacked", 0) == 0 ? move_prepacked(value, target) : value);
            }
            ++result_.external_moved;
            return out;
        }

        if (type == Message::initializer && !keep_inline && options_.self && t.raw) {
            const uint64_t size   = t.raw->end - t.raw->body;
            const uint64_t offset = add(options_.self->offset, t.raw->body);
            if (size >= options_.min_size && offset % options_.alignment == 0) {
                copy_except(pos, end, { 9, 13, 14 }, out);
                put_place(out, options_.self->location, offset, size);
                put_varint(out, 14 << 3);
                put_varint(out, 1);
                ++result_.inline_moved;
                return out;
            }
        }

        in_.append(pos, end - pos, out);
        return out;
    }

    static void put_place(std::string & out, const std::string & location, uint64_t offset, uint64_t length) {
        put_entry(out, 13, "location", location);
        put_entry(out, 13, "offset", std::to_string(offset));
        put_entry(out, 13, "length", std::to_string(length));
    }

    void copy_except(uint64_t pos, uint64_t end, std::initializer_list<uint32_t> skipped, std::string & out) {
        while (pos < end) {
            const Field f = read_field(in_, pos, end);
            if (std::find(skipped.begin(), skipped.end(), f.number) == skipped.end()) {
                in_.append(f.start, f.end - f.start, out);
            }
            pos = f.end;
        }
    }

    Reader &               in_;
    const RewriteOptions & options_;
    Rewritten &            result_;
};

void collect(Reader & in, Message type, uint64_t pos, uint64_t end, int depth, std::set<std::string> & out) {
    if (depth > kMaxDepth) fail("nested too deeply");
    if (type == Message::tensor || type == Message::initializer) {
        if (const auto place = place_of(read_tensor(in, pos, end))) out.insert(place->location);
        return;
    }
    while (pos < end) {
        const Field f = read_field(in, pos, end);
        Message     child;
        if (f.wire == 2 && child_of(type, f.number, child)) collect(in, child, f.body, f.end, depth + 1, out);
        pos = f.end;
    }
}

} // namespace

std::optional<Place> external_place(Reader & in, const Field & tensor) {
    return place_of(read_tensor(in, tensor.body, tensor.end));
}

std::set<std::string> external_locations(const Blob & model) {
    Reader                in(model);
    std::set<std::string> out;
    collect(in, Message::model, 0, in.size(), 0, out);
    return out;
}

std::string data_name(const std::string & model_file, const std::string & location) {
    const std::string dir = model_file.substr(0, model_file.rfind('/') + 1);
    return std::filesystem::u8path(dir + location).lexically_normal().generic_u8string();
}

void append_range(const Blob & blob, uint64_t offset, std::optional<uint64_t> length, std::string & out) {
    if (offset > blob.size() || (length && *length > blob.size() - offset)) {
        throw Error("external data is too short for the model that refers to it");
    }
    const size_t n  = static_cast<size_t>(length ? *length : blob.size() - offset);
    const size_t at = out.size();
    out.resize(at + n);
    if (n) blob.read(offset, &out[at], n);
}

Rewritten rewrite(const Blob & model, const RewriteOptions & options) {
    Reader    in(model);
    Rewritten result;
    result.model = Rewriter(in, options, result).message(Message::model, 0, in.size(), 0);
    return result;
}

} // namespace transformers::onnx
