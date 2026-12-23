#include "tokenizer/encoding.h"

#include "utils/unicode.h"
#include "transformers/error.h"

#include <algorithm>

namespace transformers {

namespace {

template <class Encoding, class F> void for_each_list(Encoding && e, F && f) {
    f(e.ids);
    f(e.type_ids);
    f(e.attention_mask);
    f(e.special_tokens_mask);
    f(e.sequence_ids);
    f(e.tokens);
    f(e.offsets);
    f(e.word_ids);
}

template <class F> void for_each_list(Encoding & a, const Encoding & b, F && f) {
    f(a.ids, b.ids);
    f(a.type_ids, b.type_ids);
    f(a.attention_mask, b.attention_mask);
    f(a.special_tokens_mask, b.special_tokens_mask);
    f(a.sequence_ids, b.sequence_ids);
    f(a.tokens, b.tokens);
    f(a.offsets, b.offsets);
    f(a.word_ids, b.word_ids);
}

Encoding slice(const Encoding & e, size_t start, size_t end) {
    Encoding out;
    for_each_list(out, e, [&](auto & to, const auto & from) {
        if (!from.empty()) to.assign(from.begin() + static_cast<std::ptrdiff_t>(start), from.begin() + static_cast<std::ptrdiff_t>(end));
    });
    return out;
}

void truncate(Encoding & e, size_t length, size_t stride, Side side, bool overflowing) {
    const size_t size = e.size();
    if (length >= size) return;
    if (stride >= length && overflowing && length > 0) throw Error("the stride of the truncation must be less than the number of tokens that are left for the text");
    std::vector<Encoding> rest;
    if (overflowing && length == 0) rest.push_back(slice(e, 0, size));
    for (size_t moved = length - std::min(stride, length); overflowing && length > 0; moved += length - stride) {
        const size_t covered = std::min(moved + length, size);
        rest.push_back(side == Side::right ? slice(e, moved, covered) : slice(e, size - covered, size - moved));
        if (covered == size) break;
    }
    e             = side == Side::right ? slice(e, 0, length) : slice(e, size - length, size);
    e.overflowing = std::move(rest);
}

void append(Encoding & to, const Encoding & from) {
    for_each_list(to, from, [](auto & a, const auto & b) { a.insert(a.end(), b.begin(), b.end()); });
}

Encoding joined(const Encoding & a, const Encoding & b) {
    Encoding out = slice(a, 0, a.size());
    append(out, b);
    return out;
}

// With each part that overflows, every combination.
void merge(Encoding & to, const Encoding & from) {
    std::vector<Encoding> overflowing;
    for (const auto & a : to.overflowing) {
        overflowing.push_back(joined(a, from));
        for (const auto & b : from.overflowing) overflowing.push_back(joined(a, b));
    }
    for (const auto & b : from.overflowing) overflowing.push_back(joined(to, b));
    append(to, from);
    to.overflowing = std::move(overflowing);
}

// The position `count` characters on, or the end; and the one before, or `at` when there are not so many.
size_t forward(std::string_view text, size_t at, size_t count) {
    size_t to = at;
    for (; count > 0 && to < text.size(); --count) {
        do ++to;
        while (to < text.size() && unicode::is_continuation(text[to]));
    }
    return count > 0 ? text.size() : to;
}
size_t back(std::string_view text, size_t at, size_t count) {
    size_t to = at;
    for (; count > 0 && to > 0; --count) {
        do --to;
        while (to > 0 && unicode::is_continuation(text[to]));
    }
    return count > 0 ? at : to;
}

// Characters and not bytes, because the space may be one that was put before the text. Its offsets are
// those of the first character.
void trim_offsets(Encoding & e, bool add_prefix_space, const tokenizer::Source & source) {
    const auto is_space = [](char32_t c) { return c == 0x120 || unicode::is_whitespace(c); };
    for (size_t i = 0; i < e.offsets.size(); ++i) {
        const auto s        = unicode::decode(e.tokens[i]);
        auto       leading  = static_cast<size_t>(std::find_if_not(s.begin(), s.end(), is_space) - s.begin());
        const auto trailing = static_cast<size_t>(std::find_if_not(s.rbegin(), s.rend(), is_space) - s.rbegin());
        if (leading == 0 && trailing == 0) continue;
        Offsets &  o    = e.offsets[i];
        const auto text = source(e.sequence_ids[i], e.word_ids[i]);
        if (leading == 1 && add_prefix_space && (i == 0 || o.start == 0)) leading = 0;
        o.start = std::min(forward(text, o.start, leading), o.end);
        o.end   = std::max(back(text, o.end, trailing), o.start);
    }
    for (auto & part : e.overflowing) trim_offsets(part, add_prefix_space, source);
}

void set_type(Encoding & e, int64_t type_id) {
    std::fill(e.type_ids.begin(), e.type_ids.end(), type_id);
    for (auto & part : e.overflowing) set_type(part, type_id);
}

} // namespace

void tokenizer::truncate(Encoding & text, Encoding * pair, size_t room, const Truncation & t, Side side, bool overflowing) {
    const size_t first = text.size(), second = pair ? pair->size() : 0;
    if (first + second <= room) return;
    const auto cut = [&](Encoding & e, size_t length) { transformers::truncate(e, length, t.stride, side, overflowing); };
    if (room == 0) {
        cut(text, 0);
        if (pair) cut(*pair, 0);
        return;
    }
    if (t.strategy == Truncation::Strategy::longest_first) {
        if (!pair) return cut(text, room);
        // The shorter one keeps all of its tokens if that leaves as many for the other.
        size_t less = std::min(first, second), more = less > room ? less : std::max(less, room - less);
        if (less + more > room) {
            less = room / 2;
            more = less + room % 2;
        }
        cut(text, first > second ? more : less);
        cut(*pair, first > second ? less : more);
        return;
    }
    const bool only_first = t.strategy == Truncation::Strategy::only_first;
    if (!only_first && !pair) throw Error("the truncation is for the second text, and there is none");
    Encoding &   target = only_first ? text : *pair;
    const size_t remove = first + second - room;
    if (target.size() <= remove) throw Error("the text to truncate is too short to make the texts fit");
    cut(target, target.size() - remove);
}

Encoding tokenizer::post_process(const PostProcessor & processor, Encoding text, std::optional<Encoding> pair, bool add_special_tokens, const Source & source) {
    for (const auto & trim : processor.trims) {
        trim_offsets(text, trim.add_prefix_space, source);
        if (pair) trim_offsets(*pair, trim.add_prefix_space, source);
    }
    // An encoding without tokens does not tell whether it is with offsets.
    const bool offsets = !text.offsets.empty() || (pair && !pair->offsets.empty()) || (text.size() == 0 && (!pair || pair->size() == 0));
    Encoding   out;
    bool       empty = true;
    for (const auto & part : pair ? processor.pair : processor.single) {
        if (part.sequence >= 0) {
            Encoding & e = part.sequence == 0 || !pair ? text : *pair;
            set_type(e, part.type_id);
            if (empty) out = e;
            else merge(out, e);
        } else {
            if (!add_special_tokens) continue;
            const size_t n = part.ids.size();
            Encoding     e;
            e.ids = part.ids;
            e.type_ids.assign(n, part.type_id);
            e.attention_mask.assign(n, 1);
            e.special_tokens_mask.assign(n, 1);
            e.sequence_ids.assign(n, -1);
            if (offsets) {
                e.tokens = part.tokens;
                e.offsets.assign(n, {});
                e.word_ids.assign(n, -1);
            }
            merge(out, e);
        }
        empty = false;
    }
    return out;
}

std::optional<std::pair<size_t, size_t>> Encoding::word_to_tokens(int32_t word, int32_t sequence) const {
    std::optional<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < word_ids.size(); ++i) {
        if (word_ids[i] != word || sequence_ids[i] != sequence) continue;
        out = { out ? out->first : i, i + 1 };
    }
    return out;
}

std::optional<Offsets> Encoding::word_to_offsets(int32_t word, int32_t sequence) const {
    const auto range = word_to_tokens(word, sequence);
    if (!range) return std::nullopt;
    return Offsets{ offsets[range->first].start, offsets[range->second - 1].end };
}

std::optional<size_t> Encoding::offset_to_token(size_t byte, int32_t sequence) const {
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (sequence_ids[i] == sequence && byte >= offsets[i].start && byte < offsets[i].end) return i;
    }
    return std::nullopt;
}

std::optional<int32_t> Encoding::offset_to_word(size_t byte, int32_t sequence) const {
    const auto token = offset_to_token(byte, sequence);
    if (!token || word_ids[*token] < 0) return std::nullopt;
    return word_ids[*token];
}

void pad(const Tokenizer & tokenizer, std::vector<Encoding> & encodings, const Padding & padding) {
    size_t length = padding.length;
    if (length == 0) {
        for (const auto & e : encodings) length = std::max(length, e.size());
    }
    if (padding.multiple_of > 0) length = (length + padding.multiple_of - 1) / padding.multiple_of * padding.multiple_of;
    const bool left = padding.side.value_or(tokenizer.padding_side()) == Side::left;
    for (auto & e : encodings) {
        if (!e.overflowing.empty()) {
            Padding same = padding;
            same.length  = length;
            pad(tokenizer, e.overflowing, same);
        }
        if (e.size() >= length) continue;
        const auto id = padding.id ? padding.id : tokenizer.pad_token_id();
        if (!id) throw Error("texts of different lengths need a padding token, and the tokenizer has none");
        const size_t n   = length - e.size();
        const auto   add = [&](auto & list, const auto & value) { list.insert(left ? list.begin() : list.end(), n, value); };
        const bool   offsets = e.offsets.size() == e.size();
        add(e.ids, *id);
        add(e.type_ids, padding.type_id);
        add(e.attention_mask, int64_t(0));
        add(e.special_tokens_mask, int64_t(1));
        add(e.sequence_ids, int32_t(-1));
        if (offsets) {
            add(e.tokens, tokenizer.id_to_token(*id));
            add(e.offsets, Offsets{});
            add(e.word_ids, int32_t(-1));
        }
    }
}

ValueMap make_batch(const Tokenizer & tokenizer, std::vector<Encoding> encodings, const Padding & padding) {
    pad(tokenizer, encodings, padding);
    const size_t length = encodings.empty() ? 0 : encodings[0].size();
    const Shape  shape{ static_cast<int64_t>(encodings.size()), static_cast<int64_t>(length) };
    Tensor       ids(DType::i64, shape), mask(DType::i64, shape), types(DType::i64, shape);
    for (size_t row = 0; row < encodings.size(); ++row) {
        const auto & e = encodings[row];
        if (e.size() != length) throw Error("the texts are longer than the padding");
        std::copy(e.ids.begin(), e.ids.end(), ids.as<int64_t>() + row * length);
        std::copy(e.attention_mask.begin(), e.attention_mask.end(), mask.as<int64_t>() + row * length);
        std::copy(e.type_ids.begin(), e.type_ids.end(), types.as<int64_t>() + row * length);
    }
    return { { "input_ids", make_value(ids) }, { "attention_mask", make_value(mask) }, { "token_type_ids", make_value(types) } };
}

ValueMap encode_batch(const Tokenizer & tokenizer, const std::vector<TextInput> & inputs, size_t length, bool add_special_tokens) {
    EncodeOptions options;
    options.add_special_tokens    = add_special_tokens;
    options.truncation.max_length = length ? length : tokenizer.max_length();
    std::vector<Encoding> encodings;
    for (const auto & input : inputs) encodings.push_back(tokenizer.encode(input.text, input.pair, options));
    Padding padding;
    padding.length = length;
    return make_batch(tokenizer, std::move(encodings), padding);
}

} // namespace transformers
