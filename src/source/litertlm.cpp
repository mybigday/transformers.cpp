// The container of LiteRT-LM, shown as the files of a model repo. Version 1 of the format:
// https://github.com/google-ai-edge/LiteRT-LM/blob/main/schema/core/litertlm_header_schema.fbs
#include "nlohmann/json.hpp"
#include "source/sentencepiece_to_json.h"
#include "transformers/error.h"
#include "transformers/source.h"
#include "utils/flatbuffer.h"
#include "utils/inflate.h"
#include "utils/protobuf.h"
#include "utils/string.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>

namespace transformers {

namespace {

using json = nlohmann::ordered_json;

constexpr char     kMagic[]     = "LITERTLM";
constexpr uint64_t kHeaderBegin = 32;
constexpr uint64_t kMaxHeader   = 16 << 20;
constexpr uint64_t kMaxUnpacked = 512 << 20; // of a tokenizer

enum SectionType : uint8_t { kModel = 3, kSentencePiece = 4, kLlmMetadata = 5, kTokenizer = 6, kWeights = 7 };
constexpr uint8_t kStringValue = 9; // of the union VData

[[noreturn]] void fail(const std::string & why) { throw Error("invalid .litertlm file: " + why); }

template <typename T> T read_at(const Blob & blob, uint64_t at) {
    T out;
    blob.read(at, &out, sizeof(T));
    return out;
}

// What LlmModelType calls a model, as transformers does. Others have no model_type.
struct Family {
    uint32_t     field;
    const char * model_type;
    const char * architecture;
};
constexpr Family kFamilies[] = {
    { 2, "gemma3n", "Gemma3nForConditionalGeneration" }, { 3, "gemma3_text", "Gemma3ForCausalLM" }, { 4, "gemma3_text", "Gemma3ForCausalLM" },
    { 5, "qwen3", "Qwen3ForCausalLM" },                  { 7, "qwen2", "Qwen2ForCausalLM" },        { 8, "gemma4", "Gemma4ForConditionalGeneration" },
    { 11, "lfm2", "Lfm2ForCausalLM" },
};

// Calls f(field) for each field of a message.
void each_field(protobuf::Reader & in, uint64_t begin, uint64_t end, const std::function<void(const protobuf::Field &)> & f) {
    while (begin < end) {
        const auto field = protobuf::read_field(in, begin, end);
        f(field);
        begin = field.end;
    }
}

struct Affixes {
    std::string prefix, suffix;
};

// LlmMetadata, as far as there are options for it.
struct Metadata {
    // A token by its text, or as ids.
    struct Token {
        std::string          text;
        std::vector<int64_t> ids;
    };
    std::vector<Token>             start, stops;
    std::map<std::string, Affixes> roles;
    std::string                    chat_template;
    const Family *                 family = nullptr;
    json                           sampling = json::object();

    explicit Metadata(const Blob & blob) {
        protobuf::Reader in(blob, ".litertlm file");
        const auto   text = [&](const protobuf::Field & f) { return in.string(f.body, f.end - f.body); };
        const auto   real = [&](const protobuf::Field & f) {
            if (f.wire != 5) fail("bad metadata");
            const std::string bytes = text(f);
            float             value;
            std::memcpy(&value, bytes.data(), 4);
            return value;
        };
        const auto token = [&](const protobuf::Field & f) {
            Token out;
            each_field(in, f.body, f.end, [&](const protobuf::Field & t) {
                if (t.number == 2) out.text = text(t);
                if (t.number != 1) return;
                each_field(in, t.body, t.end, [&](const protobuf::Field & ids) {
                    if (ids.number != 1) return;
                    if (ids.wire == 0) out.ids.push_back(static_cast<int64_t>(ids.value));
                    for (uint64_t at = ids.body; ids.wire == 2 && at < ids.end;) out.ids.push_back(static_cast<int64_t>(protobuf::read_varint(in, at, ids.end)));
                });
            });
            return out;
        };
        const auto affixes = [&](const protobuf::Field & f) {
            Affixes out;
            each_field(in, f.body, f.end, [&](const protobuf::Field & a) {
                if (a.number == 1) out.prefix = text(a);
                if (a.number == 2) out.suffix = text(a);
            });
            return out;
        };
        each_field(in, 0, in.size(), [&](const protobuf::Field & f) {
            if (f.number == 1) start.push_back(token(f));
            if (f.number == 2) stops.push_back(token(f));
            if (f.number == 3) {
                each_field(in, f.body, f.end, [&](const protobuf::Field & role) {
                    if (role.number >= 1 && role.number <= 3) roles[role.number == 1 ? "user" : role.number == 2 ? "assistant" : "system"] = affixes(role);
                });
            }
            if (f.number == 4) sampler(in, f, real);
            if (f.number == 6) {
                each_field(in, f.body, f.end, [&](const protobuf::Field & type) {
                    for (const auto & known : kFamilies) {
                        if (known.field == type.number) family = &known;
                    }
                });
            }
            if (f.number == 7) chat_template = text(f);
        });
        if (chat_template.empty() && !roles.empty()) chat_template = template_of(roles);
    }

private:
    void sampler(protobuf::Reader & in, const protobuf::Field & f, const std::function<float(const protobuf::Field &)> & real) {
        constexpr uint64_t kGreedy = 3;
        uint64_t           type    = 0;
        each_field(in, f.body, f.end, [&](const protobuf::Field & s) {
            if (s.number == 1) type = s.value;
            if (s.number == 2 && s.value > 0) sampling["top_k"] = s.value;
            if (s.number == 3) sampling["top_p"] = real(s);
            if (s.number == 4) sampling["temperature"] = real(s);
        });
        const bool greedy = type == kGreedy || sampling.value("top_k", 0) == 1 || sampling.value("temperature", 1.0) <= 0;
        if (greedy) sampling = { { "do_sample", false } };
        else if (type) sampling["do_sample"] = true;
    }

    // Older files only have what comes before and after the message of each role.
    static std::string template_of(const std::map<std::string, Affixes> & roles) {
        const auto literal = [](const std::string & s) { return json(s).dump(); }; // the same escapes as in Jinja
        std::string out = "{% for message in messages %}";
        for (const auto & [role, affixes] : roles) {
            out += "{% if message['role'] == '" + role + "' %}{{ " + literal(affixes.prefix) + " + message['content'] + " + literal(affixes.suffix) + " }}{% endif %}";
        }
        const auto model = roles.find("assistant");
        out += "{% endfor %}";
        if (model != roles.end()) out += "{% if add_generation_prompt %}{{ " + literal(model->second.prefix) + " }}{% endif %}";
        return out;
    }
};

// Tokens that tokenizer.json lists apart from the vocabulary, which is much larger and not read here.
struct AddedTokens {
    std::map<std::string, int64_t> ids;
    std::map<int64_t, std::string> texts;

    explicit AddedTokens(const std::string & tokenizer) {
        const size_t key = tokenizer.find("\"added_tokens\""), begin = key == std::string::npos ? key : tokenizer.find('[', key);
        if (begin == std::string::npos) return;
        // The array ends at the first bracket outside of a string.
        size_t end = begin + 1;
        for (bool quoted = false; end < tokenizer.size() && (quoted || tokenizer[end] != ']'); ++end) {
            if (quoted && tokenizer[end] == '\\') ++end;
            else if (tokenizer[end] == '"') quoted = !quoted;
        }
        if (end >= tokenizer.size()) fail("bad tokenizer");
        const auto list = json::parse(tokenizer.begin() + static_cast<std::ptrdiff_t>(begin), tokenizer.begin() + static_cast<std::ptrdiff_t>(end) + 1, nullptr, false);
        if (!list.is_array()) fail("bad tokenizer");
        for (const auto & t : list) {
            const auto id   = t.at("id").get<int64_t>();
            const auto text = t.at("content").get<std::string>();
            ids[text]       = id;
            texts[id]       = text;
        }
    }
};

class LiteRtLmSource final : public ModelSource {
public:
    explicit LiteRtLmSource(BlobPtr file) : file_(std::move(file)) {
        if (file_->size() < kHeaderBegin) fail("no header");
        const auto major = read_at<uint32_t>(*file_, 8);
        if (major != 1) throw Error("the .litertlm file has version " + std::to_string(major) + " of the format, which is not supported");
        const auto end = read_at<uint64_t>(*file_, 24);
        if (end < kHeaderBegin || end > file_->size() || end - kHeaderBegin > kMaxHeader) fail("bad header");
        const std::string        bytes = file_->slice(kHeaderBegin, end - kHeaderBegin)->text();
        const flatbuffer::Buffer buffer(bytes.data(), bytes.size());
        const auto               list = flatbuffer::Table::root(buffer).table(1);
        if (!list) fail("no sections");
        const auto sections = list->vector(0);
        for (uint32_t i = 0; i < sections.count; ++i) {
            const auto section = list->element(sections, i);
            const auto begin = section.get<uint64_t>(1), stop = section.get<uint64_t>(2);
            if (begin < end || stop < begin || stop > file_->size()) fail("a section is out of bounds");
            add(section.get<uint8_t>(3), file_name(section), file_->slice(begin, stop - begin));
        }
    }

    std::vector<FileEntry> list() const override {
        describe();
        std::vector<FileEntry> out;
        for (const auto & [name, blob] : files_) out.push_back({ name, blob->size() });
        return out;
    }

    BlobPtr find(const std::string & name) const override {
        // The large files are there from the start; the others take time to make.
        if (const auto it = graphs_.find(name); it != graphs_.end()) return it->second;
        // One model can use the weights of another.
        constexpr char kOther[] = "tflite_weights:";
        if (starts_with(name, kOther)) {
            const auto it = graphs_.find(file_name(name.substr(sizeof(kOther) - 1)) + ".tflite_weights");
            return it == graphs_.end() ? nullptr : it->second;
        }
        if (ends_with(name, ".tflite") || ends_with(name, "_weights")) return nullptr;
        describe();
        const auto it = files_.find(name);
        return it == files_.end() ? nullptr : it->second;
    }

private:
    static std::string file_name(const flatbuffer::Table & section) {
        const auto  items = section.vector(0);
        std::string type;
        for (uint32_t i = 0; i < items.count; ++i) {
            const auto item = section.element(items, i);
            if (item.string(0) != "model_type" || item.get<uint8_t>(1) != kStringValue) continue;
            if (const auto value = item.table(2)) type = value->string(0);
        }
        return file_name(type);
    }

    // For a TfLiteModelType, such as "tf_lite_embedder": the name that its graph has in repos for other runtimes
    static std::string file_name(std::string type) {
        type = lowercase_ascii(type);
        if (starts_with(type, "tf_lite_")) type.erase(0, 8);
        if (type.empty() || type == "prefill_decode") return "model";
        if (type == "embedder") return "embed_tokens";
        for (const char c : type) {
            if (!(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '_') fail("bad name of a model");
        }
        return type;
    }

    void add(uint8_t type, const std::string & name, BlobPtr blob) {
        BlobPtr * to = nullptr;
        if (type == kModel) to = &graphs_[name + ".tflite"];
        if (type == kWeights) to = &graphs_[name + ".tflite_weights"];
        if (type == kTokenizer) to = &tokenizer_;
        if (type == kSentencePiece) to = &sentencepiece_;
        if (type == kLlmMetadata) to = &metadata_;
        if (!to) return; // for other uses
        if (*to) fail("a section is there twice");
        *to = std::move(blob);
    }

    void put(const std::string & name, std::string text) const {
        const auto owner = std::make_shared<const std::string>(std::move(text));
        files_[name]     = memory_blob(owner->data(), owner->size(), owner);
    }

    void describe() const {
        try {
            make_files();
        } catch (const json::exception & e) { // such as text that is not UTF-8
            fail(e.what());
        }
    }

    void make_files() const {
        std::call_once(once_, [this] {
            files_ = graphs_;
            std::string tokenizer;
            if (tokenizer_) {
                if (tokenizer_->size() < 8) fail("bad tokenizer");
                const auto size = read_at<uint64_t>(*tokenizer_, 0);
                if (size > kMaxUnpacked) fail("the tokenizer is too large");
                const std::string packed = tokenizer_->slice(8, tokenizer_->size() - 8)->text();
                tokenizer                = inflate(packed.data(), packed.size(), static_cast<size_t>(size));
            }
            if (sentencepiece_) files_["tokenizer.model"] = sentencepiece_;
            if (sentencepiece_ && !tokenizer_) tokenizer = sentencepiece_to_json(*sentencepiece_);
            if (metadata_) describe(Metadata(*metadata_), AddedTokens(tokenizer));
            if (!tokenizer.empty()) put("tokenizer.json", std::move(tokenizer));
        });
    }

    void describe(const Metadata & metadata, const AddedTokens & added) const {
        json config, generation = metadata.sampling, tokenizer = json::object();
        if (metadata.family) config["model_type"] = metadata.family->model_type;
        config["architectures"] = json::array({ metadata.family ? metadata.family->architecture : "AutoModelForCausalLM" });

        const auto id_of = [&](const Metadata::Token & t) -> std::optional<int64_t> {
            if (t.ids.size() == 1) return t.ids[0];
            const auto it = added.ids.find(t.text);
            return it != added.ids.end() ? std::optional<int64_t>(it->second) : std::nullopt;
        };
        const auto text_of = [&](const Metadata::Token & t) {
            const auto it = t.ids.size() == 1 ? added.texts.find(t.ids[0]) : added.texts.end();
            return it != added.texts.end() ? it->second : t.text;
        };
        json stops = json::array();
        for (const auto & t : metadata.stops) {
            if (const auto id = id_of(t)) stops.push_back(*id);
        }
        if (!stops.empty()) generation["eos_token_id"] = stops;
        if (!metadata.stops.empty() && !text_of(metadata.stops[0]).empty()) tokenizer["eos_token"] = text_of(metadata.stops[0]);
        if (!metadata.start.empty() && !text_of(metadata.start[0]).empty()) tokenizer["bos_token"] = text_of(metadata.start[0]);

        put("config.json", config.dump());
        put("generation_config.json", generation.dump());
        put("tokenizer_config.json", tokenizer.dump());
        if (metadata.chat_template.empty()) return;
        // LiteRT-LM puts the first token before the text of the template.
        const bool begins = !tokenizer.contains("bos_token") || metadata.chat_template.find("bos_token") != std::string::npos;
        put("chat_template.jinja", (begins ? "" : "{{ bos_token }}") + metadata.chat_template);
    }

    BlobPtr                                file_, tokenizer_, sentencepiece_, metadata_;
    std::map<std::string, BlobPtr>         graphs_;
    mutable std::once_flag                 once_;
    mutable std::map<std::string, BlobPtr> files_;
};

} // namespace

bool is_litertlm(const Blob & file) {
    char magic[8];
    if (file.size() < sizeof(magic)) return false;
    file.read(0, magic, sizeof(magic));
    return std::memcmp(magic, kMagic, sizeof(magic)) == 0;
}

ModelSourcePtr open_litertlm(BlobPtr container) {
    if (!is_litertlm(*container)) fail("it does not begin as one");
    return std::make_shared<LiteRtLmSource>(std::move(container));
}

} // namespace transformers
