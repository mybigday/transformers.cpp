#include "tokenizer/response/token_text.h"

#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>

namespace transformers::tokenizer {

namespace {

constexpr char kMark[] = "\xef\xb7\x92"; // U+FDD2, a noncharacter: not in text

} // namespace

ControlTokens::ControlTokens(const Tokenizer & tokenizer) : sorted_(tokenizer.control_tokens()) {
    for (const auto & token : sorted_) {
        const auto id = tokenizer.token_to_id(token);
        if (id) ids_[*id] = token;
        AddedToken plain;
        plain.content = token;
        matcher_.add(id.value_or(-1), std::move(plain), token);
        longest_ = std::max(longest_, token.size());
    }
    std::sort(sorted_.begin(), sorted_.end());
}

const std::string * ControlTokens::find(int64_t id) const {
    const auto it = ids_.find(id);
    return it != ids_.end() ? &it->second : nullptr;
}

std::string ControlTokens::mark(const std::string & text) const {
    std::string out;
    matcher_.split(text, false, false, [&](size_t start, size_t end) { out.append(text, start, end - start); }, [&](int64_t, size_t start, size_t end) {
        for (size_t i = start; i < end; ++i) {
            if (i > start && !unicode::is_continuation(text[i])) out += kMark;
            out += text[i];
        }
    });
    return out;
}

size_t ControlTokens::certain(const std::string & text) const {
    size_t cut = text.size();
    for (size_t i = text.size() - std::min(text.size(), longest_ ? longest_ - 1 : 0); i < text.size(); ++i) {
        // Of the tokens that are not before this end of the text, the first ones begin with it, if any does.
        const std::string_view tail(text.data() + i, text.size() - i);
        const auto             it = std::upper_bound(sorted_.begin(), sorted_.end(), tail, [](std::string_view s, const std::string & token) { return s < token; });
        if (it != sorted_.end() && starts_with(*it, tail)) {
            cut = i;
            break;
        }
    }
    if (cut == text.size()) return cut;
    // Not in the middle of a whole one.
    size_t out = cut;
    matcher_.split(text, false, false, [](size_t, size_t) {}, [&](int64_t, size_t start, size_t end) {
        if (start < cut && cut < end) out = start;
    });
    return out;
}

void remove_marks(std::string & text) {
    if (text.find(kMark) != std::string::npos) text = replace_text(std::move(text), kMark, "");
}

Json without_marks(const Json & value) {
    if (value.is_string()) {
        std::string text = value.get<std::string>();
        remove_marks(text);
        return text;
    }
    if (value.is_array()) {
        Json out = Json::array();
        for (const auto & v : value) out.push_back(without_marks(v));
        return out;
    }
    if (value.is_object()) {
        Json out = Json::object();
        for (const auto & v : value.items()) {
            std::string key = v.key();
            remove_marks(key);
            out[key] = without_marks(v.value());
        }
        return out;
    }
    return value;
}

std::string TokenText::feed(const std::vector<int64_t> & ids) {
    std::string out;
    for (size_t i = 0; i < ids.size();) {
        if (const std::string * token = control_tokens_->find(ids[i])) {
            std::string before = stream_.step(ids[i++]); // also what was not complete before it
            if (!remove_suffix(before, *token)) before.clear();
            out += mark(before, true) + *token;
            continue;
        }
        std::vector<int64_t> run;
        while (i < ids.size() && !control_tokens_->find(ids[i])) run.push_back(ids[i++]);
        out += mark(stream_.step(run), false);
    }
    return out;
}

std::string TokenText::mark(const std::string & text, bool last) {
    held_ += text;
    const size_t end = last ? held_.size() : control_tokens_->certain(held_);
    std::string  out = control_tokens_->mark(held_.substr(0, end));
    held_.erase(0, end);
    return out;
}

} // namespace transformers::tokenizer
