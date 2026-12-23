// The time to encode a text, on one thread: bench_tokenizer <tokenizer.json> <text file>
#include "transformers/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const auto read = [](const char * path) {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    const auto          tokenizer = transformers::Tokenizer::from_json(read(argv[1]));
    const std::string   text      = read(argv[2]);
    size_t              tokens    = 0;
    std::vector<double> ms;
    for (int i = 0; i < 60; ++i) {
        const auto start = std::chrono::steady_clock::now();
        tokens           = tokenizer->encode(text).ids.size();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%zu bytes, %zu tokens: %.3f ms\n", text.size(), tokens, ms[ms.size() / 2]);
}
