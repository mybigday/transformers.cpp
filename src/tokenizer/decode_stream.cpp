#include "transformers/error.h"
#include "transformers/tokenizer.h"
#include "utils/string.h"

namespace transformers {

namespace {

// Incomplete characters decode to U+FFFD.
bool is_complete(const std::string & s) { return !ends_with(s, "\xef\xbf\xbd"); }

} // namespace

DecodeStream::DecodeStream(const Tokenizer & tokenizer, bool skip_special_tokens) : tokenizer_(&tokenizer) {
    options_.skip_special_tokens = skip_special_tokens;
    options_.clean_up_spaces     = false; // it changes text that is already out
}

std::string DecodeStream::decode() const { return tokenizer_->decode(ids_, options_); }

// The text of an id can depend on the ids before it. So this decodes the last few together, of which
// the first ones, whose text is `prefix_`, are out already.
std::string DecodeStream::step(int64_t id) { return step(std::vector<int64_t>{ id }); }

std::string DecodeStream::step(const std::vector<int64_t> & ids) {
    if (prefix_.empty() && !ids_.empty()) {
        std::string text = decode();
        if (is_complete(text)) {
            prefix_       = std::move(text);
            prefix_index_ = ids_.size();
        }
    }
    ids_.insert(ids_.end(), ids.begin(), ids.end());
    const std::string text = decode();
    if (text.size() <= prefix_.size() || !is_complete(text)) return {};
    if (!starts_with(text, prefix_)) throw Error("a token changed text that is already decoded");
    std::string  out  = text.substr(prefix_.size());
    const size_t kept = ids_.size() - prefix_index_;
    ids_.erase(ids_.begin(), ids_.begin() + static_cast<std::ptrdiff_t>(prefix_index_));
    prefix_       = decode();
    prefix_index_ = kept;
    return out;
}

std::string DecodeStream::finish() {
    const std::string text = decode();
    std::string       out  = starts_with(text, prefix_) ? text.substr(prefix_.size()) : std::string();
    ids_.clear();
    prefix_.clear();
    prefix_index_ = 0;
    return out;
}

} // namespace transformers
