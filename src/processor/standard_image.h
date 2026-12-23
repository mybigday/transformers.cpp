#pragma once

#include "processor/image_transforms.h"

#include <array>
#include <optional>

namespace transformers {

// The steps that nearly all image processors have: resize, crop, rescale, normalize and pad, as the config says. The
// classes that do one of them in another way derive from this.
class StandardImageProcessor : public ImageProcessor {
public:
    explicit StandardImageProcessor(nlohmann::json config);

    ValueMap operator()(const std::vector<Image> & images) const override;

protected:
    // What is done to the pixels, before they become numbers. The default resizes and crops.
    virtual Image prepare(const Image & rgb) const;

    // The size for an image that has another one, if the config has one.
    virtual std::optional<Size> target_size(Size image) const;

    // The size for all images of a batch, which have up to `largest`. What is missing becomes zeros.
    virtual Size padded_size(Size largest) const { return largest; }

    // When an int is the size: whether it is that of both sides, or of the shorter one.
    bool square_ = true;

    // Whether images of different sizes can be one batch, with a mask for what is not padding.
    bool pads_ = false, masks_ = false;

    std::optional<math::Filter> filter_; // for resizing
    std::array<float, 4>        mean_{}, std_{ 1, 1, 1, 1 };
    double                      scale_ = 1.0 / 255; // of the pixels, before mean and std
    float                       offset_ = 0;        // after `scale_`
    int                         divide_ = 1; // how often by std
    bool                        bgr_ = false;

    // The number for each byte of a channel. transformers computes each step with float32 and rounds, and so must this:
    // the smallest difference can move many pixels to another step of a quantized model.
    using Numbers = std::array<float, 256>;
    Numbers rescaled() const;
    float   normalized(float x, size_t channel) const;

    using Table = std::array<Numbers, 3>;
    Table table() const; // both of these steps, for each channel

    // The pixels as numbers: one plane after the other, in which rows are `width` and planes `plane` numbers apart.
    void write_planes(const Image & rgb, const Table & table, float * out, size_t width, size_t plane) const;
};

// Square parts of an image as numbers, one after the other: that at x, y in pixels.
void write_patch(const Image & rgb, const std::array<std::array<float, 256>, 3> & table, size_t x, size_t y, size_t side, bool channels_first, float * out);

// The size with this shorter side and the same proportions, rounded down.
Size with_shorter_side(Size image, int64_t shorter);

} // namespace transformers
