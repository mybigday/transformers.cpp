#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

const json & special_token(const json & all, const std::string & id) {
    if (const auto it = all.find(id); it != all.end()) return *it;
    for (const auto & one : all) { // some files have it under another name
        if (one.value("id", "") == id) return one;
    }
    throw Error("the template in tokenizer.json has the unknown special token '" + id + "'");
}

std::vector<PostProcessor::Part> make_parts(const json & list, const json & special_tokens) {
    std::vector<PostProcessor::Part> out;
    for (const auto & item : list) {
        PostProcessor::Part part;
        if (item.contains("Sequence")) {
            part.sequence = item["Sequence"].at("id").get_ref<const std::string &>() == "B" ? 1 : 0;
            part.type_id  = item["Sequence"].at("type_id").get<int64_t>();
        } else {
            const auto & token   = item.at("SpecialToken");
            const std::string id = token.at("id");
            const auto &      special = special_token(special_tokens, id);
            part.type_id         = token.at("type_id").get<int64_t>();
            part.ids             = special.at("ids").get<std::vector<int64_t>>();
            part.tokens          = special.at("tokens").get<std::vector<std::string>>();
            if (part.ids.size() != part.tokens.size()) throw Error("tokenizer.json has a special token with more ids than tokens");
        }
        out.push_back(std::move(part));
    }
    return out;
}

PostProcessor make_template(const json & config) {
    const auto &  special = config.at("special_tokens");
    PostProcessor out;
    out.single = make_parts(config.at("single"), special);
    static const json kPair = json::parse(R"([{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}])");
    out.pair                = make_parts(config.contains("pair") ? config["pair"] : kPair, special);
    return out;
}

} // namespace

TFCPP_REGISTER(template_processing) {
    registry.add_post_processor("TemplateProcessing", make_template);
}

} // namespace transformers::tokenizer
