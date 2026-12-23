#include "media.h"

#include "api_error.h"
#include "math/resample_audio.h"

#include "dr_flac.h"
#include "dr_mp3.h"
#include "dr_wav.h"
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace transformers::serve {

namespace {

// A small file can be a huge image or hours of silence.
constexpr int64_t  kMaxPixels  = 50'000'000;
constexpr uint64_t kMaxSamples = 400'000'000; // of all channels: 1.2 hours of stereo at 48 kHz

constexpr char kBase64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

uint8_t byte(std::string_view s, size_t at) { return static_cast<uint8_t>(s[at]); }

// How the camera was held, from the EXIF data of a JPEG file: 1 to 8, and 1 for upright
int orientation(std::string_view s) {
    const auto big = [&](size_t at, size_t size) { return size == 2 ? byte(s, at) << 8 | byte(s, at + 1) : 0; };
    for (size_t at = 2; at + 4 <= s.size() && byte(s, at) == 0xff && byte(s, at + 1) != 0xda;) {
        const auto size = static_cast<size_t>(big(at + 2, 2));
        if (size < 2 || at + 2 + size > s.size()) break;
        const std::string_view part = s.substr(at + 4, size - 2);
        if (byte(s, at + 1) == 0xe1 && part.size() > 14 && part.compare(0, 6, std::string_view("Exif\0\0", 6)) == 0) {
            const std::string_view tiff   = part.substr(6);
            const bool             little = tiff[0] == 'I';
            const auto             read   = [&](size_t from, size_t count) {
                uint32_t value = 0;
                for (size_t i = 0; i < count; ++i) value = value << 8 | (from + count <= tiff.size() ? byte(tiff, from + (little ? count - 1 - i : i)) : 0);
                return value;
            };
            const size_t table = read(4, 4), entries = read(table, 2);
            for (size_t i = 0; i < entries && table + 2 + (i + 1) * 12 <= tiff.size(); ++i) {
                const size_t entry = table + 2 + i * 12;
                if (read(entry, 2) != 0x0112) continue;
                const uint32_t value = read(entry + 8, 2);
                return value >= 1 && value <= 8 ? static_cast<int>(value) : 1;
            }
        }
        at += 2 + size;
    }
    return 1;
}

Image turned(Image in, int how) {
    if (how == 1) return in;
    const bool swaps = how >= 5;
    Image      out;
    out.width    = swaps ? in.height : in.width;
    out.height   = swaps ? in.width : in.height;
    out.channels = in.channels;
    out.pixels.resize(in.pixels.size());
    uint8_t * to = out.pixels.data();
    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            int from_x = swaps ? y : x, from_y = swaps ? x : y;
            if (how == 2 || how == 3 || how == 7 || how == 8) from_x = in.width - 1 - from_x;
            if (how == 3 || how == 4 || how == 6 || how == 7) from_y = in.height - 1 - from_y;
            const uint8_t * from = in.pixels.data() + (static_cast<size_t>(from_y) * static_cast<size_t>(in.width) + static_cast<size_t>(from_x)) * 3;
            to                   = std::copy(from, from + 3, to);
        }
    }
    return out;
}

// Reads all frames with `read(count, to)`, and makes one channel of them.
template <class Read> std::vector<float> mono(size_t channels, Read && read) {
    constexpr size_t   kFrames = 4096;
    std::vector<float> out, part(kFrames * channels);
    uint64_t           samples = 0;
    while (const auto count = static_cast<size_t>(read(kFrames, part.data()))) {
        if ((samples += count * channels) > kMaxSamples) throw ApiError(413, "the audio is too long");
        for (size_t i = 0; i < count; ++i) {
            float sum = 0;
            for (size_t c = 0; c < channels; ++c) sum += part[i * channels + c];
            out.push_back(sum / static_cast<float>(channels));
        }
    }
    return out;
}

} // namespace

std::string encode_base64(std::string_view bytes) {
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const uint32_t bits = uint32_t(byte(bytes, i)) << 16 | (i + 1 < bytes.size() ? uint32_t(byte(bytes, i + 1)) << 8 : 0) | (i + 2 < bytes.size() ? byte(bytes, i + 2) : 0);
        out += kBase64[bits >> 18];
        out += kBase64[bits >> 12 & 63];
        out += i + 1 < bytes.size() ? kBase64[bits >> 6 & 63] : '=';
        out += i + 2 < bytes.size() ? kBase64[bits & 63] : '=';
    }
    return out;
}

std::string decode_base64(std::string_view text) {
    static const auto values = [] {
        std::array<int8_t, 256> all{};
        all.fill(-1);
        for (int i = 0; i < 64; ++i) all[static_cast<uint8_t>(kBase64[i])] = static_cast<int8_t>(i);
        all['-'] = 62; // as in URLs
        all['_'] = 63;
        return all;
    }();
    std::string out;
    out.reserve(text.size() / 4 * 3);
    uint32_t bits  = 0;
    int      count = 0;
    while (!text.empty() && text.back() == '=') text.remove_suffix(1);
    for (const char c : text) {
        if (c == '\n' || c == '\r') continue;
        const int value = values[static_cast<uint8_t>(c)];
        if (value < 0) throw ApiError(400, "the data is not valid base64");
        bits = bits << 6 | static_cast<uint32_t>(value);
        if ((count += 6) >= 8) out += static_cast<char>(bits >> (count -= 8) & 0xff);
    }
    return out;
}

Image decode_image(std::string_view file) {
    const auto * data = reinterpret_cast<const stbi_uc *>(file.data());
    const int    size = static_cast<int>(std::min<size_t>(file.size(), 1 << 30));
    Image        out;
    int          channels = 0;
    if (!stbi_info_from_memory(data, size, &out.width, &out.height, &channels)) throw ApiError(400, "the image cannot be read: it must be JPEG or PNG");
    if (static_cast<int64_t>(out.width) * out.height > kMaxPixels) throw ApiError(413, "the image is too large");
    const std::unique_ptr<stbi_uc, void (*)(void *)> pixels(stbi_load_from_memory(data, size, &out.width, &out.height, &channels, 3), stbi_image_free);
    if (!pixels) throw ApiError(400, std::string("the image cannot be read: ") + stbi_failure_reason());
    out.pixels.assign(pixels.get(), pixels.get() + static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3);
    return turned(std::move(out), byte(file, 0) == 0xff ? orientation(file) : 1);
}

Audio decode_audio(std::string_view file, int sampling_rate) {
    std::vector<float> samples;
    uint32_t           rate  = 0;
    const auto         check = [&](uint32_t channels, uint32_t found) {
        if (channels < 1 || channels > 32 || found < 4000 || found > 400000) throw ApiError(400, "the audio has a strange format");
        rate = found;
    };
    drwav  wav;
    drmp3  mp3;
    drflac * flac = nullptr;
    if (drwav_init_memory(&wav, file.data(), file.size(), nullptr)) {
        const std::unique_ptr<drwav, drwav_result (*)(drwav *)> close(&wav, drwav_uninit);
        check(wav.channels, wav.sampleRate);
        samples = mono(wav.channels, [&](size_t count, float * to) { return drwav_read_pcm_frames_f32(&wav, count, to); });
    } else if ((flac = drflac_open_memory(file.data(), file.size(), nullptr))) {
        const std::unique_ptr<drflac, void (*)(drflac *)> close(flac, drflac_close);
        check(flac->channels, flac->sampleRate);
        samples = mono(flac->channels, [&](size_t count, float * to) { return drflac_read_pcm_frames_f32(flac, count, to); });
    } else if (drmp3_init_memory(&mp3, file.data(), file.size(), nullptr)) { // last, as it takes nearly anything
        const std::unique_ptr<drmp3, void (*)(drmp3 *)> close(&mp3, drmp3_uninit);
        check(mp3.channels, mp3.sampleRate);
        samples = mono(mp3.channels, [&](size_t count, float * to) { return drmp3_read_pcm_frames_f32(&mp3, count, to); });
    }
    if (samples.empty()) throw ApiError(400, "the audio cannot be read: it must be WAV, MP3 or FLAC");
    for (float & x : samples) x = std::isfinite(x) ? x : 0; // a WAV file can have any float
    return { math::resample_audio(samples.data(), samples.size(), static_cast<int>(rate), sampling_rate), sampling_rate };
}

std::string to_pcm16(const Audio & audio) {
    std::string out(audio.samples.size() * 2, '\0');
    for (size_t i = 0; i < audio.samples.size(); ++i) {
        const auto value = static_cast<uint16_t>(static_cast<int16_t>(std::lrint(std::clamp(audio.samples[i], -1.0f, 1.0f) * 32767)));
        out[2 * i]       = static_cast<char>(value & 0xff);
        out[2 * i + 1]   = static_cast<char>(value >> 8);
    }
    return out;
}

std::string to_wav(const Audio & audio) {
    const std::string data   = to_pcm16(audio);
    std::string       out    = "RIFF";
    const auto        number = [&](size_t value, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i) out += static_cast<char>(value >> (8 * i) & 0xff);
    };
    const auto rate = static_cast<size_t>(audio.sampling_rate);
    number(36 + data.size(), 4);
    out += "WAVEfmt ";
    number(16, 4);       // of this part
    number(1, 2);        // PCM
    number(1, 2);        // channel
    number(rate, 4);
    number(rate * 2, 4); // bytes per second
    number(2, 2);        // bytes per sample
    number(16, 2);       // bits
    out += "data";
    number(data.size(), 4);
    return out + data;
}

} // namespace transformers::serve
