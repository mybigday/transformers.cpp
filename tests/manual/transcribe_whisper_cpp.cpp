// The part of benchmark.py that runs whisper.cpp:
//   transcribe_whisper_cpp <ggml model> <audio.wav> <threads> <runs>
// Prints one line for each run, as transcribe.cpp does. It is not in the build of this library. With whisper.cpp built in build/:
//   c++ -O2 -std=c++17 -I <whisper.cpp>/include -I <whisper.cpp>/ggml/include tests/manual/transcribe_whisper_cpp.cpp
//       -L <whisper.cpp>/build/bin -lwhisper -Wl,-rpath-link,<whisper.cpp>/build/bin -o <whisper.cpp>/build/bin/transcribe_whisper_cpp
#include "whisper.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) return std::fputs("usage: transcribe_whisper_cpp <ggml model> <audio.wav> <threads> <runs>\n", stderr), 1;
    std::ifstream     file(argv[2], std::ios::binary);
    const std::string wav((std::istreambuf_iterator<char>(file)), {}); // 16 kHz, 16-bit, mono
    const size_t      at = wav.find("data");
    if (at == std::string::npos) return std::fputs("error: not a WAV file\n", stderr), 1;
    std::vector<int16_t> whole((wav.size() - at - 8) / 2);
    std::memcpy(whole.data(), wav.data() + at + 8, whole.size() * 2);
    std::vector<float> samples;
    for (const int16_t s : whole) samples.push_back(static_cast<float>(s) / 32768);

    whisper_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto load    = whisper_context_default_params();
    load.use_gpu = false;
    whisper_context * model = whisper_init_from_file_with_params(argv[1], load);
    if (!model) return std::fputs("error: cannot load the model\n", stderr), 1;

    // The same work as in transcribe.cpp: always the most likely token, once, without timestamps.
    auto options            = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    options.n_threads       = std::atoi(argv[3]);
    options.language        = "en";
    options.greedy.best_of  = 1;
    options.temperature_inc = 0;
    options.no_timestamps   = true;
    options.no_context      = true;
    options.print_progress  = false;
    for (int run = 0; run < std::atoi(argv[4]); ++run) {
        const auto start = std::chrono::steady_clock::now();
        if (whisper_full(model, options, samples.data(), static_cast<int>(samples.size()))) return std::fputs("error: the run failed\n", stderr), 1;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::string  text;
        for (int i = 0; i < whisper_full_n_segments(model); ++i) text += whisper_full_get_segment_text(model, i);
        std::printf("%.1f times as fast: %s\n", static_cast<double>(samples.size()) / 16000 / seconds, text.c_str());
    }
    whisper_free(model);
}
