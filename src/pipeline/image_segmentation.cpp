#include "core/register.h"
#include "math/highest_map.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "processor/image_transforms.h"
#include "transformers/error.h"
#include "transformers/models.h"

#include <algorithm>
#include <map>

namespace transformers {

namespace {

// White where `inside(pixel)`
template <class F> Image mask_of(const Image & image, F inside) {
    Image mask = make_image(size_of(image), 1);
    for (size_t i = 0; i < mask.pixels.size(); ++i) mask.pixels[i] = inside(i) ? 255 : 0;
    return mask;
}

class Segmenter final : public Pipeline<ImageSegmentation> {
public:
    explicit Segmenter(ModelContext & context) : processor_(context.processor()), model_(context.load<ImageSegmentationModel>()), labels_(context.config()) {}

    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options & options) override {
        std::vector<Output> out;
        for (const auto & image : inputs) {
            const auto   logits = model_->logits(processor_->image_processor()({ image }));
            const Shape  shape  = logits.masks.shape();
            const bool   objects = logits.classes.dtype() != DType::undefined;
            if (shape.size() != 4 || shape[0] != 1) throw Error("expected one map for each label or object");
            const Maps maps{ logits.masks.as<float>(), static_cast<size_t>(shape[1]), static_cast<size_t>(shape[3]), static_cast<size_t>(shape[2]), {} };
            if (!objects && options.subtask == Subtask::panoptic) throw Error("the model does not tell objects apart: it is for semantic segmentation");
            if (!objects) {
                out.push_back(semantic(image, maps));
                continue;
            }
            const Shape classes = logits.classes.shape();
            if (classes.size() != 3 || classes[1] != shape[1] || classes[2] < 2) throw Error("expected logits of the labels for each object");
            const auto labels = static_cast<size_t>(classes[2]);
            out.push_back(options.subtask == Subtask::semantic ? semantic(image, by_label(logits.classes.as<float>(), labels, maps)) : panoptic(image, logits.classes.as<float>(), labels, maps, options));
        }
        return out;
    }

private:
    using Subtask = ImageSegmentation::Subtask;
    using Segment = ImageSegmentation::Segment;

    struct Maps {
        const float *      data;
        size_t             count, width, height;
        std::vector<float> owned;

        size_t        pixels() const { return width * height; }
        const float * map(size_t i) const { return (owned.empty() ? data : owned.data()) + i * pixels(); }

        // Of the size of the image
        void enlarge(const float * map, const Image & image, std::vector<float> & out) const {
            const auto w = static_cast<size_t>(image.width), h = static_cast<size_t>(image.height);
            out.resize(w * h);
            math::interpolate(map, width, height, out.data(), w, h);
        }
    };

    Output semantic(const Image & image, const Maps & maps) const {
        std::vector<float> large;
        math::HighestMap   highest(static_cast<size_t>(image.width) * static_cast<size_t>(image.height));
        for (size_t l = 0; l < maps.count; ++l) {
            maps.enlarge(maps.map(l), image, large);
            highest.add(large.data());
        }
        const auto &      owner = highest.owner();
        std::vector<bool> there(maps.count);
        for (const int32_t l : owner) there[static_cast<size_t>(l)] = true;
        Output out;
        for (size_t l = 0; l < maps.count; ++l) {
            if (there[l]) out.push_back({ labels_[l], std::nullopt, mask_of(image, [&](size_t i) { return owner[i] == static_cast<int32_t>(l); }) });
        }
        return out;
    }

    // A map for each label, from those of the objects
    static Maps by_label(const float * classes, size_t labels, const Maps & objects) {
        Maps out{ nullptr, labels - 1, objects.width, objects.height, {} };
        out.owned.resize(out.count * out.pixels());
        std::vector<float> mask(out.pixels());
        for (size_t q = 0; q < objects.count; ++q) {
            const auto scores = math::softmax(classes + q * labels, labels);
            std::transform(objects.map(q), objects.map(q) + mask.size(), mask.begin(), math::sigmoid);
            for (size_t l = 0; l < out.count; ++l) {
                float * to = out.owned.data() + l * mask.size();
                for (size_t i = 0; i < mask.size(); ++i) to[i] += scores[l] * mask[i];
            }
        }
        return out;
    }

    Output panoptic(const Image & image, const float * classes, size_t labels, const Maps & maps, const Options & options) const {
        struct Object {
            size_t label;
            float  score;
            size_t pixels = 0, visible = 0; // with a probability above the threshold, and where it is the highest one
        };
        std::vector<Object> objects;
        std::vector<float>  small(maps.pixels()), large;
        math::HighestMap    highest(static_cast<size_t>(image.width) * static_cast<size_t>(image.height));
        for (size_t q = 0; q < maps.count; ++q) {
            const auto   scores = math::softmax(classes + q * labels, labels);
            const size_t label  = static_cast<size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
            if (label + 1 == labels || !(scores[label] > options.threshold)) continue;
            Object object{ label, scores[label] };
            std::transform(maps.map(q), maps.map(q) + small.size(), small.begin(), math::sigmoid);
            maps.enlarge(small.data(), image, large);
            for (float & x : large) {
                x *= object.score;
                object.pixels += x >= options.mask_threshold;
            }
            highest.add(large.data());
            objects.push_back(object);
        }
        if (objects.empty()) return {};

        const auto & owner = highest.owner();
        for (const int32_t i : owner) ++objects[static_cast<size_t>(i)].visible;
        Output                   out;
        std::map<size_t, size_t> fused; // where the segment of a label is
        for (size_t k = 0; k < objects.size(); ++k) {
            const Object & o = objects[k];
            if (o.visible == 0 || o.pixels == 0 || !(static_cast<float>(o.visible) / static_cast<float>(o.pixels) > options.overlap_mask_area_threshold)) continue;
            const std::string label = labels_[o.label];
            Image             mask  = mask_of(image, [&](size_t i) { return owner[i] == static_cast<int32_t>(k); });
            if (const auto it = fused.find(o.label); it != fused.end()) {
                Segment & whole = out[it->second];
                for (size_t i = 0; i < mask.pixels.size(); ++i) whole.mask.pixels[i] |= mask.pixels[i];
                whole.score = std::max(*whole.score, o.score);
                continue;
            }
            if (std::find(options.labels_to_fuse.begin(), options.labels_to_fuse.end(), label) != options.labels_to_fuse.end()) fused[o.label] = out.size();
            out.push_back({ label, o.score, std::move(mask) });
        }
        return out;
    }

    std::shared_ptr<const Processor>        processor_;
    std::unique_ptr<ImageSegmentationModel> model_;
    Labels                                  labels_;
};

// How much each pixel belongs to the foreground, as a grey image of the size of the input
class Foreground {
public:
    explicit Foreground(ModelContext & context) : processor_(context.processor()), model_(context.load<BackgroundRemovalModel>()) {}

    Image operator()(const Image & image) const {
        const Tensor x = model_->foreground(processor_->image_processor()({ image }));
        return resize(to_image(x.as<float>(), { x.shape()[2], x.shape()[1] }, 1, false), size_of(image), math::Filter::bilinear);
    }

private:
    std::shared_ptr<const Processor>        processor_;
    std::unique_ptr<BackgroundRemovalModel> model_;
};

class ForegroundSegmenter final : public Pipeline<ImageSegmentation> {
public:
    explicit ForegroundSegmenter(ModelContext & context) : foreground_(context) {}
    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options &) override {
        std::vector<Output> out;
        for (const auto & image : inputs) out.push_back({ { "", std::nullopt, foreground_(image) } });
        return out;
    }

private:
    Foreground foreground_;
};

class BackgroundRemover final : public Pipeline<BackgroundRemoval> {
public:
    explicit BackgroundRemover(ModelContext & context) : foreground_(context) {}
    std::vector<Image> run_batch(const std::vector<Image> & inputs, const Options &) override {
        std::vector<Image> out;
        for (const auto & image : inputs) {
            const Image mask = foreground_(image), rgb = to_rgb(image);
            Image       all  = make_image(size_of(image), 4);
            for (size_t i = 0; i < mask.pixels.size(); ++i) {
                std::copy_n(rgb.pixels.data() + i * 3, 3, all.pixels.data() + i * 4);
                all.pixels[i * 4 + 3] = mask.pixels[i];
            }
            out.push_back(std::move(all));
        }
        return out;
    }

private:
    Foreground foreground_;
};

} // namespace

TFCPP_REGISTER(image_segmentation) {
    registry.add<ImageSegmentation>({
        ImageSegmentationModel::name,
        [](const ModelContext & c) { return c.supports<ImageSegmentationModel>(); },
        [](ModelContext & c) { return std::make_unique<Segmenter>(c); },
    });
    registry.add<ImageSegmentation>({
        BackgroundRemovalModel::name,
        [](const ModelContext & c) { return c.supports<BackgroundRemovalModel>() && !c.supports<ImageSegmentationModel>(); },
        [](ModelContext & c) { return std::make_unique<ForegroundSegmenter>(c); },
    });
    registry.add<BackgroundRemoval>({
        BackgroundRemovalModel::name,
        [](const ModelContext & c) { return c.supports<BackgroundRemovalModel>(); },
        [](ModelContext & c) { return std::make_unique<BackgroundRemover>(c); },
    });
}

} // namespace transformers
