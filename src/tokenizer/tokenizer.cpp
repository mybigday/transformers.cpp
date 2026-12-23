#include "transformers/tokenizer.h"

#include "tokenizer/added_vocabulary.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/encoding.h"
#include "tokenizer/registry.h"

#include <algorithm>
#include <map>
#include <utility>

namespace transformers {

namespace {

using tokenizer::AlignedText;
using tokenizer::json;
using tokenizer::Registry;

Side side_of(const std::string & name) { return !name.empty() && (name[0] == 'l' || name[0] == 'L') ? Side::left : Side::right; }

AlignedText slice(const AlignedText & t, size_t start, size_t end) {
    AlignedText out;
    out.text     = t.text.substr(start, end - start);
    out.tracked  = t.tracked;
    out.at_start = t.at_start && start == 0;
    if (t.tracked) {
        out.spans.assign(t.spans.begin() + static_cast<std::ptrdiff_t>(start), t.spans.begin() + static_cast<std::ptrdiff_t>(end));
        out.origin = out.spans[0].start;
    }
    return out;
}

class JsonTokenizer final : public Tokenizer {
public:
    JsonTokenizer(const json & file, const json & config, const ChatTemplates & chat_templates) {
        const auto part = [&](const char * key) -> const json & {
            static const json none;
            const auto        it = file.find(key);
            return it == file.end() ? none : *it;
        };
        const Registry & registry = Registry::builtin();
        if (const auto & c = part("normalizer"); !c.is_null()) normalizer_ = registry.normalizer(c);
        if (const auto & c = part("pre_tokenizer"); !c.is_null()) pre_tokenizer_ = registry.pre_tokenizer(c);
        if (const auto & c = part("post_processor"); !c.is_null()) post_processor_ = registry.post_processor(c);
        if (const auto & c = part("decoder"); !c.is_null()) decoder_ = registry.decoder(c);
        mark_gap_ = std::max<size_t>(decode_tokens({ kMark, kMark }).size(), 2) - 2;
        auto model = registry.model(file.at("model"), tokenizer::model_type(file.at("model")));
        model->vocab.index_ids();
        model_ = std::move(model);

        for (const auto & t : part("added_tokens")) {
            AddedToken token;
            token.content     = t.at("content").get<std::string>();
            token.special     = t.value("special", false);
            token.single_word = t.value("single_word", false);
            token.lstrip      = t.value("lstrip", false);
            token.rstrip      = t.value("rstrip", false);
            token.normalized  = t.value("normalized", true);
            set_added(t.at("id").get<int64_t>(), std::move(token));
        }
        index_added();

        if (const auto & t = part("truncation"); !t.is_null()) {
            Truncation out;
            const auto strategy = string_or(t, "strategy");
            out.max_length      = t.at("max_length").get<size_t>();
            out.stride          = t.value("stride", size_t(0));
            out.side            = side_of(string_or(t, "direction"));
            out.strategy        = strategy == "OnlyFirst" ? Truncation::Strategy::only_first : strategy == "OnlySecond" ? Truncation::Strategy::only_second : Truncation::Strategy::longest_first;
            file_truncation_    = out;
        }
        if (const auto & p = part("padding"); !p.is_null()) {
            Padding out;
            if (p.at("strategy").is_object()) out.length = p["strategy"].at("Fixed").get<size_t>();
            if (p.contains("pad_to_multiple_of") && p["pad_to_multiple_of"].is_number()) out.multiple_of = p["pad_to_multiple_of"].get<size_t>();
            out.side      = side_of(string_or(p, "direction"));
            out.id        = p.value("pad_id", int64_t(0));
            out.type_id   = p.value("pad_type_id", int64_t(0));
            file_padding_ = out;
        }

        padding_side_    = side_of(string_or(config, "padding_side"));
        truncation_side_ = side_of(string_or(config, "truncation_side"));
        if (const auto it = config.find("clean_up_tokenization_spaces"); it != config.end() && it->is_boolean()) clean_up_spaces_ = it->get<bool>();
        if (const auto it = config.find("model_max_length"); it != config.end() && it->is_number()) {
            const double n = it->get<double>(); // "no limit" is written as 1e30
            if (n > 0 && n < 1e9) max_length_ = static_cast<size_t>(n);
        }
        for (const auto & item : config.items()) {
            const std::string & name = item.key();
            if (!ends_with(name, "_token")) continue;
            const auto & value = item.value();
            if (value.is_string()) special_names_[name] = value.get<std::string>();
            else if (value.is_object() && value.contains("content")) special_names_[name] = value["content"].get<std::string>();
        }
        if (const auto it = config.find("chat_template"); it != config.end()) {
            if (it->is_string()) chat_templates_["default"] = it->get<std::string>();
            else if (it->is_array()) {
                for (const auto & t : *it) chat_templates_[t.at("name").get<std::string>()] = t.at("template").get<std::string>();
            }
        }
        if (!chat_templates.empty()) chat_templates_ = chat_templates;
        if (const auto it = config.find("chat_control_tokens"); it != config.end() && it->is_array()) chat_control_tokens_ = it->get<std::vector<std::string>>();
        if (const auto name = special_token("pad_token")) pad_ = token_to_id(*name);
        if (!pad_ && file_padding_) pad_ = file_padding_->id;
    }

    Encoding encode(const std::string & text, const std::optional<std::string> & pair, const EncodeOptions & options) const override {
        const auto one = [&](const std::string & s, int32_t sequence) {
            Encoding out;
            tokenize(s, options, -1, out);
            complete(out, sequence);
            return out;
        };
        return finish(one(text, 0), pair ? std::optional<Encoding>(one(*pair, 1)) : std::nullopt, options,
                      [&](int32_t sequence, int32_t) { return std::string_view(sequence == 1 ? *pair : text); });
    }

    Encoding encode_words(const std::vector<std::string> & words, const std::optional<std::vector<std::string>> & pair, const EncodeOptions & options) const override {
        const auto all = [&](const std::vector<std::string> & list, int32_t sequence) {
            Encoding out;
            for (size_t i = 0; i < list.size(); ++i) tokenize(list[i], options, static_cast<int32_t>(i), out);
            complete(out, sequence);
            return out;
        };
        return finish(all(words, 0), pair ? std::optional<Encoding>(all(*pair, 1)) : std::nullopt, options,
                      [&](int32_t sequence, int32_t word) { return std::string_view((sequence == 1 ? *pair : words)[static_cast<size_t>(word)]); });
    }

    std::string decode(const std::vector<int64_t> & ids, const DecodeOptions & options) const override {
        tokenizer::Tokens tokens;
        for (const int64_t id : ids) {
            if (const auto it = added_.find(id); it != added_.end()) {
                if (!(options.skip_special_tokens && it->second.special)) tokens.push_back(it->second.content);
            } else if (const auto text = model_->vocab.text(id)) {
                tokens.emplace_back(*text);
            }
        }
        std::string out = decode_tokens(std::move(tokens));
        return options.clean_up_spaces.value_or(clean_up_spaces_) ? tokenizer::cleanup(std::move(out), false) : out;
    }

    std::string apply_chat_template(const std::string & messages, const ChatOptions & options) const override {
        return tokenizer::render_chat(chat_templates_, messages, options, special_names_);
    }
    void set_response_template(std::string json) { response_template_ = std::move(json); }
    bool has_chat_template() const override { return !chat_templates_.empty(); }
    std::optional<std::string> chat_template(const std::string & name) const override {
        const auto it = chat_templates_.find(name);
        return it != chat_templates_.end() ? std::optional<std::string>(it->second) : std::nullopt;
    }

    std::optional<std::string> response_template() const override { return response_template_; }
    std::vector<std::string>   control_tokens() const override {
        std::vector<std::string> literals;
        if (!chat_control_tokens_) {
            for (const auto & t : chat_templates_) {
                for (auto & text : tokenizer::literals_of(t.second)) literals.push_back(std::move(text));
            }
        }
        std::vector<std::string> out;
        for (const auto & [id, token] : added_) {
            const std::string & text    = token.content;
            const auto          is_used = [&] {
                if (chat_control_tokens_) return std::find(chat_control_tokens_->begin(), chat_control_tokens_->end(), text) != chat_control_tokens_->end();
                // Templates have spaces and line breaks as ordinary text.
                return !unicode::strip(text).empty() && std::any_of(literals.begin(), literals.end(), [&](const std::string & s) { return s.find(text) != std::string::npos; });
            };
            if (!text.empty() && (token.special || is_used())) out.push_back(text);
        }
        return out;
    }

    std::optional<int64_t> token_to_id(const std::string & token) const override {
        if (const auto it = added_ids_.find(token); it != added_ids_.end()) return it->second;
        const int64_t id = model_->vocab.find(token);
        return id >= 0 ? std::optional<int64_t>(id) : std::nullopt;
    }
    std::string id_to_token(int64_t id) const override {
        if (const auto it = added_.find(id); it != added_.end()) return it->second.content;
        return std::string(model_->vocab.text(id).value_or(""));
    }
    bool is_special(int64_t id) const override {
        const auto it = added_.find(id);
        return it != added_.end() && it->second.special;
    }

    std::string token_bytes(int64_t id) const override {
        if (is_special(id)) return {};
        std::string token = id_to_token(id);
        if (token.empty()) return {};
        if (decoder_.bytes) {
            if (auto bytes = decoder_.bytes(token)) return *bytes;
        }
        // Decoders treat the first and the last token in their own way, so this one goes between two others.
        const std::string out = decode_tokens({ kMark, std::move(token), kMark });
        const size_t      end = out.rfind(kMark);
        if (end == std::string::npos || end == 0 || out[0] != kMark[0]) return {};
        // A space before the last mark belongs to it, unless the token brings it (BPE with a suffix).
        return out.substr(1, end - 1 - std::min(mark_gap_, end - 1));
    }

    std::unordered_map<std::string, int64_t> vocab(bool with_added_tokens) const override {
        std::unordered_map<std::string, int64_t> out;
        out.reserve(model_->vocab.size() + added_.size());
        model_->vocab.for_each([&](std::string_view token, int64_t id) { out.emplace(token, id); });
        if (with_added_tokens) {
            for (const auto & [id, token] : added_) out[token.content] = id;
        }
        return out;
    }

    size_t special_token_count(bool pair) const override {
        size_t out = 0;
        for (const auto & p : pair ? post_processor_.pair : post_processor_.single) out += p.ids.size();
        return out;
    }

    std::shared_ptr<const Tokenizer> with_added_tokens(const std::vector<AddedToken> & tokens) const override {
        auto    out  = std::make_shared<JsonTokenizer>(*this);
        int64_t next = static_cast<int64_t>(model_->vocab.size());
        if (!added_.empty()) next = std::max(next, added_.rbegin()->first + 1);
        for (const auto & token : tokens) {
            if (token.content.empty()) continue;
            const auto id = out->token_to_id(token.content);
            out->set_added(id ? *id : next++, token);
        }
        out->index_added();
        return out;
    }

    std::shared_ptr<const Tokenizer> with_max_length(size_t length) const override {
        auto out         = std::make_shared<JsonTokenizer>(*this);
        out->max_length_ = length;
        return out;
    }

    size_t                     max_length() const override { return max_length_; }
    std::optional<int64_t>     pad_token_id() const override { return pad_; }
    Side                       padding_side() const override { return padding_side_; }
    std::optional<std::string> special_token(const std::string & name) const override {
        const auto it = special_names_.find(name);
        return it == special_names_.end() ? std::nullopt : std::optional<std::string>(it->second);
    }
    const std::optional<Truncation> & file_truncation() const override { return file_truncation_; }
    const std::optional<Padding> &    file_padding() const override { return file_padding_; }

private:
    static constexpr const char * kMark = "\1";

    std::string decode_tokens(tokenizer::Tokens tokens) const { return join(decoder_ ? decoder_(std::move(tokens)) : std::move(tokens)); }

    std::string join(const tokenizer::Tokens & tokens) const {
        std::string out;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i > 0 && !decoder_) out += ' ';
            out += tokens[i];
        }
        return out;
    }

    void set_added(int64_t id, AddedToken token) {
        added_ids_[token.content] = id;
        added_[id]                = std::move(token);
    }

    void index_added() {
        raw_        = {};
        normalized_ = {};
        for (const auto & [id, token] : added_) {
            AlignedText content;
            content.text = token.content;
            if (token.normalized && normalizer_) normalizer_(content);
            (token.normalized ? normalized_ : raw_).add(id, token, std::move(content.text));
        }
    }

    // `word`: the word_id of all of the text; -1: counts them.
    void tokenize(const std::string & input, const EncodeOptions & options, int32_t word, Encoding & out) const {
        if (input.size() >= UINT32_MAX) throw Error("the text is too long");
        AlignedText whole;
        whole.tracked = options.offsets;
        if (options.offsets) {
            whole.text.reserve(input.size());
            whole.spans.reserve(input.size());
            unicode::for_each(input, [&](char32_t c, size_t start, size_t end) {
                unicode::append(whole.text, c);
                whole.spans.resize(whole.text.size(), { static_cast<uint32_t>(start), static_cast<uint32_t>(end) });
            });
        } else {
            whole.text = unicode::sanitize(input);
        }

        int32_t    words = 0;
        const auto emit  = [&](int64_t id, std::string_view text, const AlignedText & from, size_t start, size_t end) {
            out.ids.push_back(id);
            if (!options.offsets) return;
            out.tokens.emplace_back(text);
            out.offsets.push_back({ from.spans[start].start, from.spans[end - 1].end });
            out.word_ids.push_back(word >= 0 ? word : words);
        };
        const auto added = [&](const AlignedText & from) {
            return [&](int64_t id, size_t start, size_t end) {
                emit(id, std::string_view(from.text).substr(start, end - start), from, start, end);
                ++words;
            };
        };
        std::vector<tokenizer::Token> tokens;
        raw_.split(whole.text, options.special_tokens_as_text, options.added_tokens_as_text, [&](size_t start, size_t end) {
            AlignedText part = slice(whole, start, end);
            if (normalizer_) normalizer_(part);
            normalized_.split(part.text, options.special_tokens_as_text, options.added_tokens_as_text, [&](size_t a, size_t b) {
                tokenizer::Pieces pieces{ slice(part, a, b), { { 0, b - a } } };
                if (pre_tokenizer_) pre_tokenizer_(pieces);
                for (const auto & piece : pieces.ranges) {
                    if (piece.start == piece.end) continue;
                    const auto text = pieces[piece];
                    tokens.clear();
                    model_->tokenize(text, tokens);
                    for (const auto & t : tokens) {
                        const auto name = !options.offsets ? std::string_view() : t.literal ? text.substr(t.start, t.end - t.start) : model_->vocab.text(t.id).value_or("");
                        emit(t.id, name, pieces.text, piece.start + t.start, piece.start + t.end);
                    }
                    ++words;
                }
            }, added(part));
        }, added(whole));
    }

    static void complete(Encoding & e, int32_t sequence) {
        e.type_ids.assign(e.size(), sequence);
        e.attention_mask.assign(e.size(), 1);
        e.special_tokens_mask.assign(e.size(), 0);
        e.sequence_ids.assign(e.size(), sequence);
    }

    Encoding finish(Encoding text, std::optional<Encoding> pair, const EncodeOptions & options, const tokenizer::Source & source) const {
        const auto & t = options.truncation;
        if (t.max_length > 0) {
            const size_t special = options.add_special_tokens ? special_token_count(pair.has_value()) : 0;
            tokenizer::truncate(text, pair ? &*pair : nullptr, t.max_length - std::min(special, t.max_length), t, t.side.value_or(truncation_side_), options.overflowing);
        }
        return tokenizer::post_process(post_processor_, std::move(text), std::move(pair), options.add_special_tokens, source);
    }

    tokenizer::Normalizer                    normalizer_;
    tokenizer::PreTokenizer                  pre_tokenizer_;
    std::shared_ptr<const tokenizer::Model>  model_;
    tokenizer::PostProcessor                 post_processor_;
    tokenizer::Decoder                       decoder_;
    size_t                                   mark_gap_ = 0; // what the decoder puts between two tokens
    std::map<int64_t, AddedToken>            added_;
    std::unordered_map<std::string, int64_t> added_ids_;
    tokenizer::AddedMatcher                  raw_, normalized_; // looked for before and after normalization
    std::map<std::string, std::string>       special_names_;    // "eos_token": "</s>"
    ChatTemplates                            chat_templates_;
    std::optional<std::vector<std::string>>  chat_control_tokens_;
    std::optional<std::string>               response_template_;
    std::optional<Truncation>                file_truncation_;
    std::optional<Padding>                   file_padding_;
    std::optional<int64_t>                   pad_;
    size_t                                   max_length_      = 0;
    Side                                     padding_side_    = Side::right;
    Side                                     truncation_side_ = Side::right;
    bool                                     clean_up_spaces_ = false;
};

} // namespace

std::shared_ptr<const Tokenizer> Tokenizer::from_json(const std::string & file, const std::string & config, const ChatTemplates & chat_templates) {
    try {
        auto out = std::make_shared<JsonTokenizer>(json::parse(file), config.empty() ? json::object() : json::parse(config), chat_templates);
        if (config.find("\"response_template\"") != std::string::npos) { // the order of its fields is that of the message
            const auto all = nlohmann::ordered_json::parse(config);
            if (const auto it = all.find("response_template"); it != all.end() && !it->is_null()) out->set_response_template(it->dump());
        }
        return out;
    } catch (const json::exception & e) {
        throw Error(std::string("invalid tokenizer: ") + e.what());
    }
}

std::shared_ptr<const Tokenizer> load_tokenizer(const ModelSource & source, const std::string & folder) {
    const std::string base = folder.empty() ? "" : folder + "/";
    const auto        text = [&](const std::string & name) {
        const auto file = source.find(base + name);
        return file ? file->text() : std::string();
    };
    Tokenizer::ChatTemplates chat_templates;
    if (auto usual = text("chat_template.jinja"); !usual.empty()) {
        chat_templates["default"] = std::move(usual);
    } else if (const auto file = text("chat_template.json"); !file.empty()) { // where processors had it before
        const auto config = json::parse(file, nullptr, false);
        if (config.is_object() && config.contains("chat_template")) chat_templates["default"] = string_or(config, "chat_template");
    }
    const std::string more = base + "additional_chat_templates/", suffix = ".jinja";
    for (const auto & file : source.list()) {
        const auto & name = file.name;
        if (name.size() <= more.size() + suffix.size() || !starts_with(name, more) || !ends_with(name, suffix)) continue;
        chat_templates[name.substr(more.size(), name.size() - more.size() - suffix.size())] = source.get(name)->text();
    }
    return Tokenizer::from_json(source.get(base + "tokenizer.json")->text(), text("tokenizer_config.json"), chat_templates);
}

} // namespace transformers
