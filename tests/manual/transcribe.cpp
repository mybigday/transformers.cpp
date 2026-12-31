// Runs a speech recognition model on a WAV file, and prints the output as JSON, and the speed:
//   transcribe <repo dir | file.gtuf> <audio.wav> [--dtype q4] [--graph-dtype decoder_model_merged=q4] [--subfolder dir]
//              [--provider WebGPU] [--threads n] [--language en] [--task translate] [--timestamps segment|word] [--chunk seconds]
//              [--stride seconds] [--repeat n] [--stream]
//              [--beams n] [--hotword phrase]... [--hotwords-score x]
// The file must have the sampling rate of the model, as 16-bit samples: ffmpeg -i in.mp3 -ar 16000 -c:a pcm_s16le audio.wav
#include "ort_library.h"
#include "nlohmann/json.hpp"
#include "transformers/error.h"
#include "transformers/ort.h"
#include "transformers/pipeline.h"
#include "wav_files.h"

#include <chrono>
#include <cstdio>

using namespace transformers;
using Task = AutomaticSpeechRecognition;

int main(int argc, char ** argv) {
    try {
        std::vector<std::string> paths;
        LoadOptions              load;
        Task::Options            options;
        size_t                   repeat = 1;
        std::string              streamed;
        bool                     stream = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a    = argv[i];
            const auto        next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
            if (a == "--dtype") load.dtype = next();
            else if (a == "--graph-dtype") {
                const std::string pair = next();
                load.graph_dtypes[pair.substr(0, pair.find('='))] = pair.substr(pair.find('=') + 1);
            }
            else if (a == "--subfolder") load.subfolder = next();
            else if (a == "--provider") load.session.providers.push_back({ next(), {} });
            else if (a == "--threads") load.session.intra_op_threads = std::stoi(next());
            else if (a == "--language") options.language = next();
            else if (a == "--task") options.task = next();
            else if (a == "--timestamps") options.timestamps = next() == "word" ? Task::Timestamps::word : Task::Timestamps::segment;
            else if (a == "--chunk") options.chunk_length_s = std::stod(next());
            else if (a == "--stride") options.stride_length_s = std::stod(next());
            else if (a == "--repeat") repeat = std::stoul(next());
            else if (a == "--stream") stream = true;
            else if (a == "--beams") options.num_beams = std::stoul(next());
            else if (a == "--hotword") options.hotwords.push_back(next());
            else if (a == "--hotwords-score") options.hotwords_score = std::stod(next());
            else paths.push_back(a);
        }
        const Audio audio = read_wav(paths.at(1));
        const auto  run   = pipeline<Task>(std::filesystem::u8path(paths[0]), make_ort_backend(ort_library()), load);
        options.on_text   = [&](size_t, const std::string & text) {
            streamed += text;
            if (stream) std::fprintf(stderr, "[%s]", text.c_str());
            return true;
        };
        for (size_t r = 0; r < repeat; ++r) {
            streamed.clear();
            const auto   start = std::chrono::steady_clock::now();
            const auto   out   = run->run(audio, options);
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), length = static_cast<double>(audio.samples.size()) / audio.sampling_rate;
            if (r == 0) {
                auto chunks = nlohmann::json::array();
                for (const auto & c : out.chunks) chunks.push_back({ { "text", c.text }, { "timestamp", { c.start, c.end } } });
                std::puts(nlohmann::json({ { "text", out.text }, { "chunks", chunks }, { "language", out.language }, { "complete", out.finish == FinishReason::stop } }).dump().c_str());
                if (streamed.compare(0, out.text.size(), out.text) != 0) throw Error("on_text got another text: " + streamed);
            }
            std::fprintf(stderr, "%.2f s of audio in %.0f ms, %.1f times as fast\n", length, took * 1000, length / took);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
