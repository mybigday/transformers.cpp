#pragma once

#include "transformers/source.h"
#include "transformers/processor.h"

#include <cctype>
#include <stdexcept>

// A binary PPM (P6) or PGM (P5) file with 8 bits per channel.
inline transformers::Image read_pnm(const std::string & path) {
    const std::string data(transformers::open_file(std::filesystem::u8path(path))->text());
    size_t            at     = 2;
    const auto        number = [&] {
        while (at < data.size() && std::isspace(static_cast<unsigned char>(data[at]))) ++at;
        int n = 0;
        for (; at < data.size() && std::isdigit(static_cast<unsigned char>(data[at])); ++at) n = n * 10 + data[at] - '0';
        return n;
    };
    transformers::Image image;
    if (data.compare(0, 2, "P6") != 0 && data.compare(0, 2, "P5") != 0) throw std::runtime_error(path + " is not a binary PPM or PGM file");
    image.channels = data[1] == '6' ? 3 : 1;
    image.width    = number();
    image.height   = number();
    if (number() != 255) throw std::runtime_error(path + " does not have 8 bits per channel");
    ++at;
    const size_t size = static_cast<size_t>(image.width) * static_cast<size_t>(image.height) * static_cast<size_t>(image.channels);
    if (data.size() < at + size) throw std::runtime_error(path + " is cut off");
    image.pixels.assign(data.begin() + static_cast<std::ptrdiff_t>(at), data.begin() + static_cast<std::ptrdiff_t>(at + size));
    return image;
}
