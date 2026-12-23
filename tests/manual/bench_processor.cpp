// Time of audio features and of image processing, on one thread. Run by hand.
#include "transformers/registry.h"

#include "math/mel_spectrogram.h"
#include "math/resample.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <tuple>

using namespace transformers;

double median_ms(const std::function<void()> & run) {
    std::vector<double> ms;
    for (int i = 0; i < 60; ++i) {
        const auto start = std::chrono::steady_clock::now();
        run();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

int main() {
    const auto processor = Registry::builtin().create_processor({ { "feature_extractor_type", "WhisperFeatureExtractor" } }, nlohmann::json::object(), nullptr);
    for (const size_t seconds : { 30, 5 }) {
        Audio    audio{ {}, 16000 };
        uint64_t x = 1;
        for (size_t i = 0; i < seconds * 16000; ++i) {
            x = x * 16807 % 2147483647;
            audio.samples.push_back(static_cast<float>(static_cast<double>(x) / 2147483647 - 0.5));
        }
        std::printf("%2zu s of audio, WhisperFeatureExtractor: %.2f ms\n", seconds, median_ms([&] { processor->feature_extractor()(audio); }));
        for (const auto * kernels : math::available_kernels()) { // the spectrogram alone
            math::SpectrogramOptions options;
            options.window  = math::hann_window(400);
            options.hop     = 160;
            options.before  = 200;
            options.filters = math::mel_filter_bank(201, 80, 0, 8000, 16000);
            const math::MelSpectrogram mel(options, *kernels);
            std::vector<float>        out(80 * 3000);
            std::printf("    spectrogram, %s: %.2f ms\n", kernels->name, median_ms([&] { mel(audio.samples.data(), audio.samples.size(), 480000, 3000, out.data()); }));
        }
    }

    uint64_t x = 1;
    Image    photo{ 1920, 1080, 3, {} };
    for (size_t i = 0; i < 1920 * 1080 * 3; ++i) photo.pixels.push_back(static_cast<uint8_t>((x = x * 16807 % 2147483647) >> 8));
    for (const auto & size : { std::tuple{ 224, 224, math::Filter::bilinear }, { 224, 224, math::Filter::bicubic }, { 1333, 750, math::Filter::bilinear }, { 3840, 2160, math::Filter::bicubic } }) {
        const int  width = std::get<0>(size), height = std::get<1>(size);
        const auto filter = std::get<2>(size);
        for (const auto * kernels : math::available_kernels()) {
            std::vector<uint8_t> out(static_cast<size_t>(width * height * 3));
            const double         ms = median_ms([&] { math::resize(photo.pixels.data(), 1920, 1080, 3, out.data(), static_cast<size_t>(width), static_cast<size_t>(height), filter, *kernels); });
            std::printf("1920 x 1080 to %d x %d, %s, %s: %.2f ms\n", width, height, filter == math::Filter::bicubic ? "bicubic" : "bilinear", kernels->name, ms);
        }
    }
    const auto images = Registry::builtin().create_processor({ { "image_processor_type", "ViTImageProcessor" }, { "size", { { "height", 224 }, { "width", 224 } } }, { "image_mean", { 0.5, 0.5, 0.5 } }, { "image_std", { 0.5, 0.5, 0.5 } } }, nlohmann::json::object(), nullptr);
    std::printf("1920 x 1080, ViTImageProcessor: %.2f ms\n", median_ms([&] { images->image_processor()({ photo }); }));
}
