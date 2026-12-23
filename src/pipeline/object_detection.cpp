#include "core/register.h"
#include "pipeline/common/labels.h"
#include "transformers/error.h"
#include "transformers/models.h"

#include <algorithm>

namespace transformers {

namespace {

// Best first, in pixels of the image
template <class Names>
std::vector<Detection> detections(std::vector<FoundObject> found, const Names & names, const Image & image, const ImageProcessor & processor, size_t top_k = 0) {
    std::stable_sort(found.begin(), found.end(), [](const FoundObject & a, const FoundObject & b) { return a.score > b.score; });
    if (top_k && found.size() > top_k) found.resize(top_k);
    const auto             frame = processor.frame(image);
    const auto             w = static_cast<float>(frame.first), h = static_cast<float>(frame.second);
    std::vector<Detection> out;
    for (const auto & f : found) out.push_back({ names[f.label], f.score, { f.box.xmin * w, f.box.ymin * h, f.box.xmax * w, f.box.ymax * h } });
    return out;
}

class ObjectDetector final : public Pipeline<ObjectDetection> {
public:
    explicit ObjectDetector(ModelContext & context) : processor_(context.processor()), model_(context.load<ObjectDetectionModel>()), labels_(context.config()) {}

    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options & options) override {
        const auto &        processor = processor_->image_processor();
        std::vector<Output> out;
        for (const auto & image : inputs) out.push_back(detections(model_->detect(processor({ image }), options.threshold), labels_, image, processor));
        return out;
    }

private:
    std::shared_ptr<const Processor>      processor_;
    std::unique_ptr<ObjectDetectionModel> model_;
    Labels                                labels_;
};

class ZeroShotObjectDetector final : public Pipeline<ZeroShotObjectDetection> {
public:
    explicit ZeroShotObjectDetector(ModelContext & context)
        : tokenizer_(context.tokenizer()), processor_(context.processor()), model_(context.load<ZeroShotObjectDetectionModel>()) {}

    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options & options) override {
        if (options.labels.empty()) throw Error("zero-shot-object-detection needs labels to look for");
        const auto &        processor = processor_->image_processor();
        std::vector<Output> out;
        for (const auto & image : inputs) {
            out.push_back(detections(model_->detect(processor({ image }), options.labels, *tokenizer_, options.threshold), options.labels, image, processor, options.top_k));
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>              tokenizer_;
    std::shared_ptr<const Processor>              processor_;
    std::unique_ptr<ZeroShotObjectDetectionModel> model_;
};

} // namespace

TFCPP_REGISTER(object_detection) {
    registry.add<ObjectDetection>({
        ObjectDetectionModel::name,
        [](const ModelContext & c) { return c.supports<ObjectDetectionModel>(); },
        [](ModelContext & c) { return std::make_unique<ObjectDetector>(c); },
    });
    registry.add<ZeroShotObjectDetection>({
        ZeroShotObjectDetectionModel::name,
        [](const ModelContext & c) { return c.supports<ZeroShotObjectDetectionModel>(); },
        [](ModelContext & c) { return std::make_unique<ZeroShotObjectDetector>(c); },
    });
}

} // namespace transformers
