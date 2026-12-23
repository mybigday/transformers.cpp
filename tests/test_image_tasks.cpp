// Resizing, the image processors, and the image tasks with graphs that are functions. The numbers are those of Pillow
// 12.1, PyTorch 2 and transformers 4.57.
#include "fake_backend.h"
#include "math/resample.h"
#include "math/highest_map.h"
#include "processor/image_transforms.h"
#include "transformers/model.h"
#include "transformers/pipeline.h"

#include <array>
#include <cmath>

using namespace transformers;
using json = nlohmann::json;

namespace {

Image pattern(int width = 13, int height = 9) {
    Image out = make_image({ width, height }, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) out.pixels[static_cast<size_t>((y * width + x) * 3 + c)] = static_cast<uint8_t>((x * 37 + y * 91 + c * 53 + x * y * 7) % 256);
        }
    }
    return out;
}

uint32_t hash(const std::vector<uint8_t> & bytes) {
    uint32_t h = 2166136261u;
    for (const uint8_t b : bytes) h = (h ^ b) * 16777619u;
    return h;
}

void test_resize() {
    struct Case {
        size_t                  width, height;
        std::array<uint32_t, 6> hashes; // for each filter
    };
    const Case cases[] = {
        { 5, 4, { 0x131650ad, 0xda3e7e6f, 0x21430067, 0x7e747118, 0x1b1f7f08, 0xbd3f7031 } },
        { 29, 17, { 0xc2402fe6, 0xbb5c0990, 0x5804f119, 0x8a2facce, 0xc2402fe6, 0xf6551d93 } },
        { 31, 3, { 0xd9fb7cd8, 0xd87c610a, 0x1f346aed, 0x63b65e85, 0x325958e0, 0xb8c1e528 } },
        { 13, 20, { 0x996938e9, 0x9bcb3514, 0xd754f28b, 0xefb5e2ee, 0x996938e9, 0x0ac4d42b } },
    };
    const Image image = pattern();
    for (const auto * kernels : math::available_kernels()) {
        for (const auto & c : cases) {
            for (size_t f = 0; f < 6; ++f) {
                std::vector<uint8_t> out(c.width * c.height * 3);
                math::resize(image.pixels.data(), 13, 9, 3, out.data(), c.width, c.height, static_cast<math::Filter>(f), *kernels);
                CHECK(hash(out) == c.hashes[f]);
            }
        }
    }
    Image red = make_image({ 13, 9 }, 1), four = make_image({ 13, 9 }, 4);
    for (size_t i = 0; i < red.pixels.size(); ++i) {
        red.pixels[i] = image.pixels[i * 3];
        for (size_t c = 0; c < 4; ++c) four.pixels[i * 4 + c] = image.pixels[i * 3 + c % 3];
    }
    CHECK(hash(resize(red, { 6, 17 }, math::Filter::bicubic).pixels) == 0xf92b9e98);
    CHECK(to_rgb(resize(four, { 29, 17 }, math::Filter::bicubic)).pixels == resize(image, { 29, 17 }, math::Filter::bicubic).pixels);
    CHECK(hash(to_grey(image).pixels) == 0xdbd87ad6);
    CHECK_ERROR(resize(image, { 0, 4 }, math::Filter::bilinear), "0 x 4");
}

void test_interpolate() {
    std::vector<float> map, square(13 * 13);
    const Image        image = pattern();
    for (size_t i = 0; i < 13 * 9; ++i) map.push_back(image.pixels[i * 3]);
    std::copy(map.begin(), map.end(), square.begin());
    const auto near = [](const std::vector<float> & a, const std::vector<float> & b) {
        for (size_t i = 0; i < b.size(); ++i) CHECK(std::abs(a.at(i) - b[i]) < 2e-3f);
    };
    for (const auto * kernels : math::available_kernels()) {
        std::vector<float> out(6 * 4);
        math::interpolate(map.data(), 13, 9, out.data(), 6, 4, false, *kernels);
        near(out, { 81.01f, 170.656f, 100.302f, 93.948f, 143.594f, 113.24f, 70.948f, 162.719f, 81.156f, 154.26f, 54.031f, 164.469f, 90.219f, 130.781f, 75.344f, 163.906f, 108.469f, 149.031f, 154.823f, 146.844f, 96.198f, 165.552f, 114.906f, 106.927f });
        math::interpolate(map.data(), 13, 9, out.data(), 6, 4, true, *kernels);
        near(out, { 65.05f, 207.601f, 82.399f, 106.615f, 155.326f, 108.566f, 59.453f, 165.81f, 66.994f, 166.658f, 16.264f, 179.397f, 75.762f, 131.708f, 60.26f, 178.822f, 103.143f, 165.852f, 176.942f, 149.767f, 81.179f, 187.844f, 112.935f, 85.76f });
        out.resize(3 * 20);
        math::interpolate(map.data(), 13, 9, out.data(), 3, 20, true, *kernels);
        near(out, { 49.194f, 235.334f, 140.805f, 77.198f, 200.84f, 105.482f, 133.821f, 128.711f, 27.741f });
        math::resize_smooth(square.data(), 13, 13, out.data(), 4, 4, *kernels);
        near(out, { 119.873f, 122.872f, 121.976f, 119.731f, 120.907f, 140.57f, 126.731f, 137.784f, 98.436f, 98.472f, 94.461f, 100.65f, 2.626f, 2.521f, 2.18f, 2.695f });
    }
    const float one = 5; // a map with one number
    float       many[6];
    math::interpolate(&one, 1, 1, many, 3, 2, true);
    math::resize_smooth(&one, 1, 1, many + 3, 3, 1);
    for (const float x : many) CHECK(std::abs(x - 5) < 1e-5f);
}

void test_images() {
    const Image image = pattern(3, 2);
    const Image right = rotate_right(image);
    CHECK(right.width == 2 && right.height == 3 && std::equal(right.pixels.begin(), right.pixels.begin() + 3, image.pixels.begin() + 9));
    const Image large = center_crop(image, { 6, 2 }); // 2 pixels on the left and 1 on the right
    CHECK(large.width == 6 && large.pixels[0] == 0 && std::equal(image.pixels.begin(), image.pixels.begin() + 9, large.pixels.begin() + 6) && large.pixels[15] == 0);
    const Image small = center_crop(image, { 1, 1 });
    CHECK(std::equal(small.pixels.begin(), small.pixels.end(), image.pixels.begin() + 3));
    const float planes[] = { -1, 0.5f, 2, 0.1f };
    CHECK(to_image(planes, { 2, 2 }, 1, true).pixels == std::vector<uint8_t>({ 0, 128, 255, 26 }));
    CHECK(to_image(planes, { 2, 2 }, 1, false).pixels == std::vector<uint8_t>({ 0, 127, 255, 25 }));
    CHECK_ERROR(check(Image{ 2, 2, 3, { 1, 2, 3 } }), "not as many");

    math::HighestMap highest(3);
    for (const std::vector<float> & map : { std::vector<float>{ 0, 2, 1 }, { 0, 1, 3 }, { -1, 5, 3 } }) highest.add(map.data());
    CHECK(highest.owner() == std::vector<int32_t>({ 0, 2, 1 }));
}

Shape shape_of(json config, const std::vector<Image> & images, bool mask = false) {
    const auto processor = Registry::builtin().create_processor(config, json::object(), nullptr);
    const auto out       = processor->image_processor()(images);
    CHECK(out.count("pixel_mask") == (mask ? 1 : 0));
    return out.at("pixel_values")->shape();
}

void test_processors() {
    const auto size = [](const char * type, json size, json more = json::object()) {
        more["image_processor_type"] = type;
        more["size"]                 = std::move(size);
        return more;
    };
    const Image wide = pattern(200, 100);
    CHECK((shape_of(size("ViTImageProcessorFast", { { "height", 20 }, { "width", 30 } }), { wide, pattern() }) == Shape{ 2, 3, 20, 30 }));
    CHECK((shape_of(size("ViTFeatureExtractor", 20), { wide }) == Shape{ 1, 3, 20, 20 }));
    CHECK((shape_of(size("CLIPImageProcessor", 20), { wide }) == Shape{ 1, 3, 20, 40 }));
    CHECK((shape_of(size("CLIPImageProcessor", { { "shortest_edge", 20 } }, { { "do_center_crop", true }, { "crop_size", 18 } }), { wide }) == Shape{ 1, 3, 18, 18 }));
    CHECK((shape_of(size("ConvNextImageProcessor", { { "shortest_edge", 224 } }), { wide }) == Shape{ 1, 3, 224, 224 }));
    CHECK((shape_of(size("DPTImageProcessor", { { "height", 60 }, { "width", 60 } }, { { "keep_aspect_ratio", true }, { "ensure_multiple_of", 14 } }), { wide }) == Shape{ 1, 3, 56, 126 }));
    CHECK((shape_of(size("DetrImageProcessor", { { "shortest_edge", 80 }, { "longest_edge", 120 } }), { wide, pattern(100, 100) }, true) == Shape{ 2, 3, 80, 120 }));
    CHECK((shape_of(size("DonutImageProcessor", { { "height", 50 }, { "width", 40 } }), { wide }) == Shape{ 1, 3, 50, 40 }));
    CHECK((shape_of({ { "image_processor_type", "Swin2SRImageProcessor" }, { "pad_size", 8 } }, { wide }) == Shape{ 1, 3, 104, 208 }));
    CHECK_ERROR(shape_of(size("CLIPImageProcessor", 20), { wide, pattern(100, 100) }), "different sizes");
    CHECK_ERROR(shape_of(size("ViTImageProcessor", { { "depth", 3 } }), { wide }), "unknown 'size'");

    // The first configs did not name a class.
    const auto of_model = [&](const char * type) {
        const json config{ { "do_resize", true }, { "size", 20 }, { "do_normalize", false } };
        return Registry::builtin().create_processor(config, json::object(), nullptr, type)->image_processor()({ wide }).at("pixel_values")->shape();
    };
    CHECK((of_model("vit") == Shape{ 1, 3, 20, 20 }) && (of_model("mobilenet_v2") == Shape{ 1, 3, 20, 40 }));
    CHECK_ERROR(of_model("new"), "no processor");

    // MobileViT reads BGR unless its config says otherwise.
    const auto first = [](json more) {
        for (const char * key : { "do_resize", "do_rescale", "do_normalize", "do_center_crop" }) more[key] = false;
        more["image_processor_type"] = "MobileViTImageProcessor";
        return Registry::builtin().create_processor(more, json::object(), nullptr)->image_processor()({ Image{ 1, 1, 3, { 1, 2, 3 } } }).at("pixel_values")->to_cpu().as<float>()[0];
    };
    CHECK(first(json::object()) == 3 && first({ { "do_flip_channel_order", true } }) == 3 && first({ { "do_flip_channel_order", false } }) == 1);
}

struct Repo {
    TempDir                      tmp;
    std::filesystem::path        dir = tmp.path;
    std::shared_ptr<FakeBackend> backend = std::make_shared<FakeBackend>();

    Repo(json config, const char * processor, Graph graph) {
        write(dir / "config.json", config.dump());
        // Pixels as they are, from 0 to 255
        write(dir / "preprocessor_config.json", json{ { "image_processor_type", processor }, { "do_resize", false }, { "do_rescale", false } }.dump());
        write(dir / "onnx" / "model.onnx", "x");
        backend->graphs["model"] = std::move(graph);
    }

    template <class Task> typename Task::Output run(const Image & image, const typename Task::Options & options = {}) { return pipeline<Task>(dir, backend)->run(image, options); }
};

ValueInfo pixels(const char * name = "pixel_values") { return info(name, DType::f32, { -1, 3, -1, -1 }); }

ValuePtr floats(Shape shape, const std::vector<float> & values) { return make_value(Tensor::from(DType::f32, std::move(shape), values)); }

void test_classification() {
    Repo repo({ { "architectures", { "XForImageClassification" } }, { "id2label", { { "0", "red" }, { "1", "blue" } } } }, "ViTImageProcessor", { { pixels("input") }, { info("logits", DType::f32, { -1, 2 }) }, [](const ValueMap & in) {
        const Tensor x = in.at("input")->to_cpu();
        return ValueMap{ { "logits", floats({ 1, 2 }, { x.as<float>()[0], x.as<float>()[8] }) } }; // of the first pixel
    } });
    const auto labels = repo.run<ImageClassification>({ 2, 2, 3, { 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0 } });
    CHECK(labels.size() == 2 && labels[0].label == "blue" && std::abs(labels[0].score - 0.880797f) < 1e-5f);
    CHECK(repo.run<ImageClassification>(make_image({ 2, 2 }, 3), { 1 }).size() == 1);
}

void test_detection() {
    const auto graph = [](std::vector<float> logits, int64_t labels) {
        return Graph{ { pixels(), info("pixel_mask", DType::i64, { -1, 4, 4 }) }, { info("logits", DType::f32, { -1, -1, labels }), info("pred_boxes", DType::f32, { -1, -1, 4 }) }, [logits, labels](const ValueMap &) {
            return ValueMap{ { "logits", floats({ 1, 2, labels }, logits) }, { "pred_boxes", floats({ 1, 2, 4 }, { 0.5f, 0.5f, 0.5f, 0.5f, 0.25f, 0.5f, 0.5f, 1 }) } };
        } };
    };
    const json  names{ { "0", "cat" }, { "1", "dog" } };
    const Image image = make_image({ 100, 40 }, 3);
    {
        Repo       repo({ { "model_type", "detr" }, { "id2label", names } }, "DetrImageProcessor", graph({ 0, 3, 0, 0, 0, 9 }, 3)); // the second one is no object
        const auto found = repo.run<ObjectDetection>(image);
        CHECK(found.size() == 1 && found[0].label == "dog" && found[0].box.xmin == 25 && found[0].box.ymin == 10 && found[0].box.xmax == 75 && found[0].box.ymax == 30);
    }
    {
        Repo       repo({ { "model_type", "rt_detr" }, { "id2label", names } }, "DetrImageProcessor", graph({ 1, 3, -4, 2 }, 2)); // two labels for one box, but never more than 2 objects
        const auto found = repo.run<ObjectDetection>(image);
        CHECK(found.size() == 2 && found[0].label == "dog" && found[1].label == "dog" && found[1].box.xmin == 0 && found[1].box.xmax == 50);
        CHECK(repo.run<ObjectDetection>(image, { 0.9f }).size() == 1);
    }
}

void test_segmentation() {
    const Image image = make_image({ 4, 2 }, 3);
    const auto  white = [](const Image & mask) { return std::vector<bool>(mask.pixels.begin(), mask.pixels.end()); };
    {
        Repo repo({ { "architectures", { "XForSemanticSegmentation" } }, { "id2label", { { "0", "sky" }, { "1", "sea" }, { "2", "sun" } } } }, "SegformerImageProcessor", { { pixels() }, { info("logits", DType::f32, { -1, 3, -1, -1 }) }, [](const ValueMap &) {
            return ValueMap{ { "logits", floats({ 1, 3, 1, 2 }, { 5, 0, 0, 5, 1, 1 }) } };
        } });
        const auto found = repo.run<ImageSegmentation>(image);
        CHECK(found.size() == 2 && found[0].label == "sky" && !found[0].score && found[1].label == "sea");
        CHECK(white(found[0].mask) == std::vector<bool>({ 1, 1, 0, 0, 1, 1, 0, 0 }) && white(found[1].mask) == std::vector<bool>({ 0, 0, 1, 1, 0, 0, 1, 1 }));
        CHECK_ERROR(repo.run<ImageSegmentation>(image, { ImageSegmentation::Subtask::panoptic, 0, 0, 0, {} }), "does not tell objects apart");
    }
    {
        // Two trees, one that is hidden behind them, and nothing
        Repo repo({ { "model_type", "maskformer" }, { "id2label", { { "0", "tree" }, { "1", "car" } } } }, "SegformerImageProcessor", { { pixels() }, { info("class_queries_logits", DType::f32, { -1, 4, 3 }), info("masks_queries_logits", DType::f32, { -1, 4, -1, -1 }) }, [](const ValueMap &) {
            return ValueMap{ { "class_queries_logits", floats({ 1, 4, 3 }, { 9, 0, 0, 9, 0, 0, 0, 8, 0, 0, 0, 9 }) },
                             { "masks_queries_logits", floats({ 1, 4, 1, 4 }, { 9, 9, -9, -9, -9, -9, 9, 9, 5, 5, 5, 5, 20, 20, 20, 20 }) } };
        } });
        const auto found = repo.run<ImageSegmentation>(image);
        CHECK(found.size() == 2 && found[0].label == "tree" && found[1].label == "tree" && *found[0].score > 0.99f && white(found[1].mask) == std::vector<bool>({ 0, 0, 1, 1, 0, 0, 1, 1 }));
        ImageSegmentation::Options options;
        options.labels_to_fuse = { "tree" };
        const auto fused       = repo.run<ImageSegmentation>(image, options);
        CHECK(fused.size() == 1 && white(fused[0].mask) == std::vector<bool>(8, true));
        options.subtask     = ImageSegmentation::Subtask::semantic;
        const auto semantic = repo.run<ImageSegmentation>(image, options);
        CHECK(semantic.size() == 1 && semantic[0].label == "tree" && !semantic[0].score);
    }
}

void test_maps() {
    const Image image = pattern(4, 2);
    {
        Repo repo({ { "model_type", "modnet" } }, "ImageFeatureExtractor", { { pixels("input") }, { info("output", DType::f32, { -1, 1, -1, -1 }) }, [](const ValueMap &) { return ValueMap{ { "output", floats({ 1, 1, 1, 2 }, { -100, 100 }) } }; } });
        const auto cut = repo.run<BackgroundRemoval>(image);
        CHECK(cut.channels == 4 && cut.pixels[3] == 0 && cut.pixels[15] == 255 && cut.pixels[4] == image.pixels[3]);
        const auto segments = repo.run<ImageSegmentation>(image);
        CHECK(segments.size() == 1 && segments[0].label.empty() && segments[0].mask.pixels[3] == 255);
    }
    {
        Repo repo({ { "model_type", "depth_anything" } }, "DPTImageProcessor", { { pixels() }, { info("predicted_depth", DType::f32, { -1, -1, -1 }) }, [](const ValueMap &) { return ValueMap{ { "predicted_depth", floats({ 1, 2, 4 }, { 1, 2, 3, 4, 5, 6, 7, 9 }) } }; } });
        const auto out = repo.run<DepthEstimation>(image);
        CHECK((out.depth.shape() == Shape{ 2, 4 }) && out.depth.as<float>()[7] == 9 && out.image.pixels[0] == 0 && out.image.pixels[1] == 31 && out.image.pixels[7] == 255);
    }
    {
        // Twice as large; the processor adds a border up to a multiple of 8
        Repo repo({ { "model_type", "swin2sr" } }, "Swin2SRImageProcessor", { { pixels() }, { info("reconstruction", DType::f32, { -1, 3, -1, -1 }) }, [](const ValueMap & in) {
            CHECK((in.at("pixel_values")->shape() == Shape{ 1, 3, 8, 8 }));
            return ValueMap{ { "reconstruction", floats({ 1, 3, 16, 16 }, std::vector<float>(3 * 256, 1)) } };
        } });
        const auto out = repo.run<ImageToImage>(image);
        CHECK(out.width == 8 && out.height == 4 && out.pixels == std::vector<uint8_t>(8 * 4 * 3, 255));
    }
    {
        Repo repo({ { "model_type", "vit" } }, "ViTImageProcessor", { { pixels() }, { info("last_hidden_state", DType::f32, { -1, -1, 2 }) }, [](const ValueMap &) { return ValueMap{ { "last_hidden_state", floats({ 1, 3, 2 }, { 1, 2, 3, 4, 5, 6 }) } }; } });
        CHECK((repo.run<ImageFeatureExtraction>(image).shape() == Shape{ 3, 2 }));
        CHECK_ERROR(repo.run<ImageFeatureExtraction>(image, { true }), "does not make one vector");
    }
}

void test_audio() { // the same kinds of tasks for audio
    TempDir    tmp;
    const auto backend = std::make_shared<FakeBackend>();
    write(tmp.path / "config.json", json{ { "architectures", { "Wav2Vec2ForSequenceClassification" } }, { "model_type", "wav2vec2" }, { "id2label", { { "0", "yes" }, { "1", "no" }, { "2", "up" } } } }.dump());
    write(tmp.path / "preprocessor_config.json", json{ { "feature_extractor_type", "Wav2Vec2FeatureExtractor" }, { "do_normalize", false } }.dump());
    write(tmp.path / "onnx" / "model.onnx", "x");
    backend->graphs["model"] = { { info("input_values", DType::f32, { -1, -1 }) }, { info("logits", DType::f32, { -1, 3 }) }, [](const ValueMap & in) {
        const Tensor x = in.at("input_values")->to_cpu();
        return ValueMap{ { "logits", floats({ 1, 3 }, { x.as<float>()[0], x.as<float>()[1], x.as<float>()[2] }) } };
    } };
    const auto                   p = pipeline<AudioClassification>(tmp.path, backend);
    AudioClassification::Options options;
    options.top_k = 2;
    auto labels   = p->run({ { 0, 2, 1 }, 16000 }, options);
    CHECK(labels.size() == 2 && labels[0].label == "no" && std::abs(labels[0].score - 0.665241f) < 1e-5f && labels[1].label == "up");
    options.multi_label = true;
    CHECK(std::abs(p->run({ { 0, 2, 1 }, 16000 }, options)[0].score - 0.880797f) < 1e-5f);
    CHECK_ERROR(p->run({ { 0, 2, 1 }, 8000 }, options), "16000");
}

} // namespace

int main() {
    try {
        test_resize();
        test_interpolate();
        test_images();
        test_processors();
        test_classification();
        test_detection();
        test_segmentation();
        test_maps();
        test_audio();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::puts("ok");
}
