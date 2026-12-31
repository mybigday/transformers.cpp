// Which classes processor configs lead to, and the features of Whisper (see fixtures/processors).
#include "check.h"
#include "transformers/model.h"
#include "transformers/registry.h"
#include "transformers/source.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <fstream>

using namespace transformers;
using json = nlohmann::json;

namespace {

Audio signal(size_t n) { // as in fixtures/processors/whisper.mjs
    Audio    out{ {}, 16000 };
    uint64_t x = 1;
    for (size_t i = 0; i < n; ++i) {
        x              = x * 16807 % 2147483647;
        const double t = static_cast<double>(i) / 16000;
        out.samples.push_back(static_cast<float>(0.5 * std::sin(2 * 3.14159265358979323846 * (100 + 300 * t) * t) + 0.05 * (static_cast<double>(x) / 2147483647 - 0.5)));
    }
    return out;
}

void test_whisper() {
    const auto golden   = json::parse(open_file(FIXTURES "/processors/whisper.json")->text());
    const auto registry = Registry::builtin();
    for (const auto & c : golden["cases"]) {
        json config            = golden["config"];
        config["feature_size"] = c["mels"];
        const auto processor   = registry.create_processor(config, json::object(), nullptr);
        const auto start       = std::chrono::steady_clock::now();
        const auto features    = (*processor)({ {}, {}, { signal(c["samples"].get<size_t>()) } }).at("input_features")->to_cpu();
        const auto ms          = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        CHECK(json(features.shape()) == c["dims"]);
        double worst = 0;
        for (size_t i = 0; i < c["values"].size(); ++i) {
            worst = std::max(worst, std::abs(c["values"][i].get<double>() - features.as<float>()[i * c["every"].get<size_t>()]));
        }
        std::printf("whisper: %zu samples, %d mels, largest difference %.2g, %.0f ms\n", c["samples"].get<size_t>(), c["mels"].get<int>(), worst, ms);
        CHECK(worst < 1e-3);
    }
}

void test_features() { // of the other models that hear
    const auto registry = Registry::builtin();
    const auto golden   = json::parse(open_file(FIXTURES "/processors/features.json")->text());
    for (const auto & c : golden["cases"]) {
        const auto processor = registry.create_processor(c["config"], json::object(), nullptr);
        const auto out       = processor->feature_extractor()(signal(c["samples"].get<size_t>()));
        const auto values    = out.at(c["name"].get<std::string>())->to_cpu(), mask = out.at("attention_mask")->to_cpu();
        CHECK(json(values.shape()) == c["dims"]);
        CHECK(mask.shape() == Shape({ 1, values.shape()[1] }));
        CHECK(std::count(mask.as<int64_t>(), mask.as<int64_t>() + mask.count(), 1) == c["mask"].get<int64_t>());
        double worst = 0;
        for (size_t i = 0; i < c["values"].size(); ++i) worst = std::max(worst, std::abs(c["values"][i].get<double>() - values.as<float>()[i * c["every"].get<size_t>()]));
        std::printf("%s: %zu samples, largest difference %.2g\n", c["config"]["feature_extractor_type"].get<std::string>().c_str(), c["samples"].get<size_t>(), worst);
        CHECK(worst < 2e-3);
    }

    // Longer than the window of Whisper
    const auto whisper = registry.create_processor({ { "feature_extractor_type", "WhisperFeatureExtractor" } }, json::object(), nullptr);
    const auto whole   = whisper->feature_extractor()(signal(16000 * 31), { false }).at("input_features")->to_cpu();
    CHECK(whole.shape() == Shape({ 1, 80, 3100 }));
    CHECK(whisper->feature_extractor()(signal(16000), { false }).at("input_features")->shape() == Shape({ 1, 80, 3000 }));
    CHECK(whisper->feature_extractor()(signal(16000)).count("attention_mask") == 0);
    const auto masked = registry.create_processor({ { "feature_extractor_type", "WhisperFeatureExtractor" }, { "return_attention_mask", true } }, json::object(), nullptr);
    const auto mask   = masked->feature_extractor()(signal(1601)).at("attention_mask")->to_cpu(); // 11 frames begin in it
    CHECK(mask.shape() == Shape({ 1, 3000 }) && std::accumulate(mask.as<int64_t>(), mask.as<int64_t>() + 3000, int64_t(0)) == 11 && mask.as<int64_t>()[10] == 1);
}

struct Extractor final : FeatureExtractor {
    using FeatureExtractor::FeatureExtractor;
    ValueMap extract(const std::vector<float> &, const FeatureOptions &) const override { return { { "audio", nullptr } }; }
};
struct Resizer final : ImageProcessor {
    using ImageProcessor::ImageProcessor;
    ValueMap operator()(const std::vector<Image> &) const override { return { { "image", nullptr } }; }
};
struct Both final : Processor { // as the processors of multimodal models
    using Processor::Processor;
    ValueMap operator()(const ProcessorInput & in) const override {
        ValueMap out = image_processor()(in.images);
        out.merge(feature_extractor()(in.audios.at(0)));
        return out;
    }
};

void test_classes() {
    Registry r = Registry::builtin();
    r.add_feature_extractor("A", [](const json & c) { return std::make_shared<Extractor>(c); });
    r.add_image_processor("I", [](const json & c) { return std::make_shared<Resizer>(c); });
    r.add_processor("Both", [](const json & c, Processor::Components parts) { return std::make_shared<Both>(c, std::move(parts)); });
    const json  none = json::object();
    const Image image{ 1, 1, 3, { 0, 0, 0 } };
    const Audio audio{ { 0 }, 8000 };

    // One component in preprocessor_config.json
    const auto a = r.create_processor({ { "feature_extractor_type", "A" }, { "sampling_rate", 8000 }, { "processor_class", "New" } }, none, nullptr);
    CHECK((*a)({ {}, {}, { audio } }).count("audio") && a->feature_extractor().sampling_rate() == 8000);
    CHECK(a->config()["processor_class"] == "New");
    CHECK_ERROR((*a)({ {}, {}, { Audio{ { 0 }, 16000 } } }), "needs audio at 8000 Hz, got 16000 Hz");
    CHECK_ERROR((*a)({ {}, { image }, {} }), "no image processor");
    CHECK_ERROR((*a)({ { "x" }, {}, {} }), "no tokenizer");
    CHECK_ERROR((*a)({ {}, { image }, { audio } }), "no image processor");
    CHECK_ERROR((*a)({}), "no input");
    // Image processors by their names over time, which some configs have two of
    r.add_image_processor("CatImageProcessor", [](const json & c) { return std::make_shared<Resizer>(c); });
    const char * names[][2] = { { "I", "" }, { "", "I" }, { "CatImageProcessorFast", "" }, { "CatFeatureExtractor", "" }, { "", "CatFeatureExtractor" },
                                { "CatImageProcessor", "CatFeatureExtractor" }, { "CatFeatureExtractor", "CatFeatureExtractor" } };
    for (const auto & [image_type, audio_type] : names) {
        json c;
        if (*image_type) c["image_processor_type"] = image_type;
        if (*audio_type) c["feature_extractor_type"] = audio_type;
        const auto p = r.create_processor(c, none, nullptr);
        CHECK((*p)({ {}, { image }, {} }).count("image"));
        CHECK_ERROR(p->feature_extractor(), "no feature extractor");
    }
    // Both in one object, and both are meant
    const auto two = r.create_processor({ { "image_processor_type", "I" }, { "feature_extractor_type", "A" }, { "sampling_rate", 8000 } }, none, nullptr);
    CHECK((*two)({ {}, { image }, {} }).count("image") && (*two)({ {}, {}, { audio } }).count("audio"));
    CHECK_ERROR(r.create_processor({ { "image_processor_type", "I" }, { "feature_extractor_type", "B" } }, none, nullptr), "feature extractor 'B' is not supported");
    // All components in processor_config.json
    for (const char * key : { "feature_extractor", "audio_processor" }) {
        const auto both = r.create_processor(none, { { "processor_class", "Both" }, { "image_processor", { { "image_processor_type", "I" }, { "size", 5 } } }, { key, { { "feature_extractor_type", "A" }, { "sampling_rate", 8000 } } } }, nullptr);
        CHECK((*both)({ {}, { image }, { audio } }).size() == 2);
        CHECK(both->image_processor().config()["size"] == 5);
    }
    // Options in processor_config.json, the component in preprocessor_config.json
    const auto split = r.create_processor({ { "image_processor_type", "I" } }, { { "processor_class", "P" }, { "image_seq_len", 169 } }, nullptr);
    CHECK(split->config()["image_seq_len"] == 169 && (*split)({ {}, { image }, {} }).count("image"));

    CHECK_ERROR(r.create_processor(none, none, nullptr), "no processor");
    CHECK_ERROR(r.create_processor({ { "feature_extractor_type", "B" } }, none, nullptr), "feature extractor 'B' is not supported");
    CHECK_ERROR(r.create_processor({ { "image_processor_type", "BFast" } }, none, nullptr), "image processor 'BFast' is not supported");
}

// The class comes from the files of the repo; an application can replace it.
void test_load() {
    TempDir      tmp;
    const auto & dir = tmp.path;
    std::ofstream(dir / "config.json") << "{}";
    std::ofstream(dir / "preprocessor_config.json") << R"({"feature_extractor_type":"WhisperFeatureExtractor","processor_class":"WhisperProcessor"})";
    const auto source = open_model(dir);
    CHECK(((*load_processor(*source))({ {}, {}, { signal(16000) } }).at("input_features")->to_cpu().shape() == Shape{ 1, 80, 3000 }));

    auto mine = Registry::builtin();
    mine.add_feature_extractor("WhisperFeatureExtractor", [](const json & c) { return std::make_shared<Extractor>(c); });
    CHECK((*load_processor(*source, mine))({ {}, {}, { signal(1) } }).count("audio"));
}

// The numbers are those of transformers 4.57, where random parts of long audio were replaced by the middle ones.
void test_audio_features() {
    const auto check = [](json config, size_t count, const char * name, const Shape & shape, const std::vector<size_t> & at, const std::vector<float> & expected) {
        Audio audio         = signal(count);
        audio.sampling_rate = config["sampling_rate"];
        const auto out      = (*Registry::builtin().create_processor(config, json::object(), nullptr))({ {}, {}, { audio } });
        const auto values   = out.at(name)->to_cpu();
        CHECK(values.shape() == shape);
        for (size_t i = 0; i < at.size(); ++i) CHECK(std::abs(values.as<float>()[at[i]] - expected[i]) < 2e-3f);
    };
    json config{ { "feature_extractor_type", "ClapFeatureExtractor" }, { "sampling_rate", 48000 }, { "max_length_s", 1 }, { "frequency_min", 50 }, { "truncation", "rand_trunc" }, { "padding", "repeatpad" } };
    const auto clap = [&](size_t count, const std::vector<float> & expected) {
        const int64_t       channels = config["truncation"] == "fusion" ? 4 : 1;
        std::vector<size_t> at;
        for (size_t k = 0; k < 7; ++k) at.push_back(k * static_cast<size_t>(channels) * 101 * 64 / 7 + k);
        check(config, count, "input_features", { 1, channels, 101, 64 }, at, expected);
    };
    clap(20000, { 12.786f, -30.878f, -27.978f, -37.585f, -28.912f, -30.91f, -100.0f });
    clap(48000, { 12.786f, -30.878f, -27.978f, -35.642f, -28.219f, -26.05f, -27.751f });
    clap(60000, { -7.263f, -0.8f, -27.868f, -23.895f, -28.126f, -28.509f, -28.955f });
    config["padding"] = "repeat";
    clap(20000, { 12.786f, -30.878f, -27.978f, -37.585f, -28.912f, -30.91f, -27.013f });
    config["truncation"] = "fusion";
    clap(48000, { 27.902f, -6.436f, -8.802f, -21.547f, 0.709f, -6.659f, -12.458f });
    clap(60000, { 23.542f, -3.775f, -10.328f, -9.672f, 0.093f, -4.37f, -14.334f });
    check({ { "feature_extractor_type", "ASTFeatureExtractor" }, { "sampling_rate", 16000 }, { "max_length", 100 } }, 8000, "input_values", { 1, 100, 128 }, { 0, 64, 127, 3000, 5000, 12799 }, { -0.04f, 0.078f, 0.343f, 0.08f, -0.532f, 0.467f });
}

} // namespace

int main() {
    test_load();
    test_classes();
    test_whisper();
    test_features();
    test_audio_features();
    std::puts("ok");
}
