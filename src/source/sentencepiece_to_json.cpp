#include "source/sentencepiece_to_json.h"

#include "nlohmann/json.hpp"
#include "utils/protobuf.h"
#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>
#include <cstring>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace transformers {

namespace {

using json = nlohmann::json;

enum PieceType : uint64_t { kNormal = 1, kUnknown = 2, kControl = 3, kUserDefined = 4, kByte = 6 };

struct Piece {
    std::string text;
    float       score = 0;
    uint64_t    type  = kNormal;
};

bool is_boundary(const std::string & s, size_t at) { return (static_cast<unsigned char>(s[at]) & 0xC0) != 0x80; }

size_t characters(std::string_view s) {
    return static_cast<size_t>(std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

// Those that mark a part of a chat are left out of decoded text; the model does not say which these are.
bool is_special(const Piece & p) {
    if (p.type != kUserDefined) return true;
    return p.text == "<mask>" || starts_with(p.text, "<|") || ends_with(p.text, "|>") || starts_with(p.text, "<start_of_") || starts_with(p.text, "<end_of_");
}

} // namespace

std::string sentencepiece_to_json(const Blob & model) {
    protobuf::Reader   in(model, "SentencePiece model");
    std::vector<Piece> pieces;
    uint64_t           type = 1; // Unigram
    bool               prefix = true, trims = true, maps = false;
    const auto         each = [&](uint64_t at, uint64_t end, const auto & f) {
        while (at < end) {
            const auto field = protobuf::read_field(in, at, end);
            f(field);
            at = field.end;
        }
    };
    const auto text_of = [&](const protobuf::Field & f) { return in.string(f.body, f.end - f.body); };
    each(0, in.size(), [&](const protobuf::Field & f) {
        if (f.number == 1) {
            Piece p;
            each(f.body, f.end, [&](const protobuf::Field & v) {
                if (v.number == 1) p.text = text_of(v);
                if (v.number == 2 && v.wire == 5) std::memcpy(&p.score, text_of(v).data(), 4);
                if (v.number == 3) p.type = v.value;
            });
            pieces.push_back(std::move(p));
        } else if (f.number == 2) { // TrainerSpec
            each(f.body, f.end, [&](const protobuf::Field & v) {
                if (v.number == 3) type = v.value;
            });
        } else if (f.number == 3) { // NormalizerSpec
            each(f.body, f.end, [&](const protobuf::Field & v) {
                if (v.number == 2) maps = v.end > v.body;
                if (v.number == 3) prefix = v.value != 0;
                if (v.number == 4) trims = v.value != 0;
            });
        }
    });
    if (type != 2) throw Error("only SentencePiece models of the type BPE are supported");
    if (maps || trims) throw Error("the SentencePiece model changes the text before it is split, which is not supported");

    std::unordered_map<std::string_view, size_t> ids;
    ids.reserve(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) ids.emplace(pieces[i].text, i);

    // BPE joins two pieces into one, and SentencePiece only has the results: every pair that makes a piece is a merge.
    struct Merge {
        std::string_view left, right;
        size_t           piece;
    };
    std::vector<Merge> merges, runs; // runs: of spaces and newlines, which are matched as a whole and so come first
    json               vocabulary = json::object(), added = json::array();
    std::string        unknown;
    bool               bytes = false;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const Piece & p      = pieces[i];
        vocabulary[p.text]   = i;
        bytes               |= p.type == kByte;
        if (p.type == kUnknown) unknown = p.text;
        bool made = false;
        if (p.type == kNormal || p.type == kUserDefined) {
            auto & to = p.type == kNormal ? merges : runs;
            for (size_t at = 1; at < p.text.size(); ++at) {
                if (!is_boundary(p.text, at)) continue;
                const std::string_view text = p.text;
                const auto             left = ids.find(text.substr(0, at)), right = left == ids.end() ? left : ids.find(text.substr(at));
                if (right == ids.end()) continue;
                to.push_back({ text.substr(0, at), text.substr(at), i });
                made = true;
            }
        }
        const bool whole = p.type == kUserDefined && !made && characters(p.text) > 1;
        if (whole || p.type == kUnknown || p.type == kControl) {
            added.push_back({ { "id", i }, { "content", p.text }, { "single_word", false }, { "lstrip", false }, { "rstrip", false }, { "normalized", false }, { "special", is_special(p) } });
        }
    }
    std::sort(merges.begin(), merges.end(), [&](const Merge & a, const Merge & b) {
        const float x = pieces[a.piece].score, y = pieces[b.piece].score;
        if (x != y) return x > y;
        return a.piece != b.piece ? a.piece < b.piece : a.left.size() > b.left.size();
    });
    std::sort(runs.begin(), runs.end(), [&](const Merge & a, const Merge & b) {
        const auto key = [](const Merge & m) { return std::make_tuple(-static_cast<int64_t>(characters(m.left)), -static_cast<int64_t>(characters(m.right)), m.piece); };
        return key(a) < key(b);
    });
    json pairs = json::array();
    for (const auto * list : { &runs, &merges }) {
        for (const auto & m : *list) pairs.push_back({ std::string(m.left), std::string(m.right) });
    }

    const std::string kSpace     = "\xe2\x96\x81";
    json              normalizer = { { "type", "Replace" }, { "pattern", { { "String", " " } } }, { "content", kSpace } };
    json              decoders   = json::array({ { { "type", "Replace" }, { "pattern", { { "String", kSpace } } }, { "content", " " } }, { { "type", "ByteFallback" } }, { { "type", "Fuse" } } });
    if (prefix) {
        normalizer = { { "type", "Sequence" }, { "normalizers", json::array({ { { "type", "Prepend" }, { "prepend", kSpace } }, normalizer }) } };
        decoders.push_back({ { "type", "Strip" }, { "content", " " }, { "start", 1 }, { "stop", 0 } });
    }
    json bpe = { { "type", "BPE" }, { "dropout", nullptr }, { "unk_token", unknown.empty() ? json() : json(unknown) }, { "continuing_subword_prefix", nullptr }, { "end_of_word_suffix", nullptr },
                 { "fuse_unk", true }, { "byte_fallback", bytes }, { "ignore_merges", false } };
    bpe["vocab"]  = std::move(vocabulary);
    bpe["merges"] = std::move(pairs);
    json out = { { "version", "1.0" }, { "truncation", nullptr }, { "padding", nullptr }, { "pre_tokenizer", nullptr }, { "post_processor", nullptr } };
    out["added_tokens"] = std::move(added);
    out["normalizer"]   = std::move(normalizer);
    out["decoder"]      = { { "type", "Sequence" }, { "decoders", std::move(decoders) } };
    out["model"]        = std::move(bpe);
    return out.dump();
}

} // namespace transformers
