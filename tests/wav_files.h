#pragma once

#include "transformers/error.h"
#include "transformers/processor.h"
#include "transformers/source.h"

#include <algorithm>
#include <string>

// A WAV file with 16-bit samples; several channels become one.
inline transformers::Audio read_wav(const std::string & path) {
    using namespace transformers;
    const std::string data = open_file(path)->text();
    const auto        u16  = [&](size_t at) { return static_cast<size_t>(static_cast<uint8_t>(data.at(at))) | static_cast<size_t>(static_cast<uint8_t>(data.at(at + 1))) << 8; };
    const auto        u32  = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
    Audio             out;
    size_t            channels = 0;
    if (data.size() < 12 || data.compare(0, 4, "RIFF") != 0) throw Error("'" + path + "' is not a WAV file");
    for (size_t at = 12; at + 8 <= data.size();) {
        const std::string name = data.substr(at, 4);
        const size_t      size = std::min(u32(at + 4), data.size() - at - 8), body = at + 8;
        if (name == "fmt ") {
            if (u16(body + 14) != 16) throw Error("'" + path + "' does not have 16-bit samples");
            channels          = u16(body + 2);
            out.sampling_rate = static_cast<int>(u32(body + 4));
        } else if (name == "data" && channels) {
            for (size_t i = body; i + 2 * channels <= body + size; i += 2 * channels) {
                float sum = 0;
                for (size_t c = 0; c < channels; ++c) sum += static_cast<float>(static_cast<int16_t>(u16(i + 2 * c)));
                out.samples.push_back(sum / static_cast<float>(channels) / 32768);
            }
        }
        at = body + size + size % 2;
    }
    return out;
}
