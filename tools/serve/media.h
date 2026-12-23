#pragma once

#include "transformers/processor.h"

#include <string>
#include <string_view>

// Images and audio in the formats that clients send. What cannot be read throws an ApiError.
namespace transformers::serve {

std::string decode_base64(std::string_view text);
std::string encode_base64(std::string_view bytes);

Image decode_image(std::string_view file);                    // JPEG or PNG, as RGB, turned as the camera was held
Audio decode_audio(std::string_view file, int sampling_rate); // WAV, MP3 or FLAC; several channels become one

std::string to_pcm16(const Audio & audio); // little endian
std::string to_wav(const Audio & audio);

} // namespace transformers::serve
