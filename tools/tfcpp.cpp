// tfcpp: inspects and converts model files, and serves models over HTTP.
#include "nlohmann/json.hpp"
#ifdef TFCPP_SERVER
#include "serve/serve_command.h"
#endif
#include "transformers/error.h"
#include "transformers/gtuf.h"
#include "transformers/optimize.h"

#include <cstdio>
#include <iostream>

namespace fs   = std::filesystem;
namespace gtuf = transformers::gtuf;

namespace {

const char kUsage[] =
    "usage:\n"
    "  tfcpp pack <repo dir> <out.gtuf> [--dtype q8,q4,...] [--meta key=value]...\n"
    "  tfcpp unpack <file.gtuf> <dir>\n"
    "  tfcpp optimize <repo dir | file.gtuf> <new dir | out.gtuf> [--dtype q4,...] [--fuse] [--keep-head]\n"
    "      rounds float weights for the logits to 8 bits where the others have 4 or 8, unless --keep-head\n"
    "      --fuse  also joins attention into operators of ONNX Runtime, for the CPU only\n"
    "  tfcpp info <file.gtuf> [--json]\n"
    "  tfcpp verify <file.gtuf>\n";

int usage() {
    std::cerr << kUsage;
#ifdef TFCPP_SERVER
    std::cerr << transformers::serve::kServeUsage;
#endif
    return 2;
}

std::vector<std::string> split(const std::string & list) {
    std::vector<std::string> out;
    for (size_t start = 0; start <= list.size();) {
        const size_t end = std::min(list.find(',', start), list.size());
        out.push_back(list.substr(start, end - start));
        start = end + 1;
    }
    return out;
}

int run(const std::vector<std::string> & args) {
    if (args.empty()) return usage();
    const std::string & command = args[0];
#ifdef TFCPP_SERVER
    if (command == "serve") {
        const int code = transformers::serve::serve_command({ args.begin() + 1, args.end() });
        return code < 0 ? usage() : code;
    }
#endif

    if (command == "pack" && args.size() >= 3) {
        gtuf::PackOptions options;
        options.warn = [](const std::string & message) { std::cerr << "warning: " << message << "\n"; };
        for (size_t i = 3; i < args.size(); i += 2) {
            if (i + 1 >= args.size()) return usage();
            const std::string & value = args[i + 1];
            if (args[i] == "--dtype") {
                for (auto & dtype : split(value)) options.dtypes.push_back(std::move(dtype));
            } else if (args[i] == "--meta" && value.find('=') != std::string::npos) {
                const size_t eq                    = value.find('=');
                options.metadata[value.substr(0, eq)] = value.substr(eq + 1);
            } else {
                return usage();
            }
        }
        gtuf::pack(*transformers::open_directory(fs::u8path(args[1])), fs::u8path(args[2]), options);
        return 0;
    }
    if (command == "optimize" && args.size() >= 3) {
        transformers::OptimizeOptions options;
        options.log  = [](const std::string & message) { std::cerr << message << "\n"; };
        options.warn = [](const std::string & message) { std::cerr << "warning: " << message << "\n"; };
        for (size_t i = 3; i < args.size(); ++i) {
            if (args[i] == "--dtype" && i + 1 < args.size()) {
                for (auto & dtype : split(args[++i])) options.dtypes.push_back(std::move(dtype));
            } else if (args[i] == "--fuse") {
                options.fuse_operators = true;
            } else if (args[i] == "--keep-head") {
                options.quantize_head = false;
            } else {
                return usage();
            }
        }
        const fs::path out = fs::u8path(args[2]);
        std::error_code none;
        if (fs::equivalent(fs::u8path(args[1]), out, none)) throw transformers::Error("cannot write over the model that it reads");
        const auto model = transformers::optimize(transformers::open_model(fs::u8path(args[1])), options);
        if (out.extension() == ".gtuf") gtuf::pack(*model, out);
        else gtuf::unpack(*model, out);
        return 0;
    }
    if (command == "unpack" && args.size() == 3) {
        gtuf::unpack(*transformers::open_gtuf(transformers::open_file(fs::u8path(args[1]))), fs::u8path(args[2]));
        return 0;
    }
    if (command == "info" && (args.size() == 2 || (args.size() == 3 && args[2] == "--json"))) {
        const auto header = gtuf::read_header(*transformers::open_file(fs::u8path(args[1])));
        if (args.size() == 3) {
            std::cout << header.json << "\n";
            return 0;
        }
        const auto json = nlohmann::json::parse(header.json);
        if (const auto metadata = json.find("metadata"); metadata != json.end() && metadata->is_object()) {
            for (const auto & [key, value] : metadata->items()) std::cout << key << ": " << (value.is_string() ? value.get<std::string>() : value.dump()) << "\n";
        }
        std::cout << std::flush;
        for (const auto & [name, entry] : header.files) {
            std::printf("%14llu %14llu  %s\n", static_cast<unsigned long long>(entry.offset),
                        static_cast<unsigned long long>(entry.size), name.c_str());
        }
        return 0;
    }
    if (command == "verify" && args.size() == 2) {
        const auto bad = gtuf::verify(*transformers::open_file(fs::u8path(args[1])));
        for (const auto & name : bad) std::cout << "MISMATCH " << name << "\n";
        if (bad.empty()) std::cout << "ok\n";
        return bad.empty() ? 0 : 1;
    }
    return usage();
}

int guarded(const std::vector<std::string> & args) {
    try {
        return run(args);
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t ** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.push_back(fs::path(argv[i]).u8string());
    return guarded(args);
}
#else
int main(int argc, char ** argv) {
    return guarded({ argv + 1, argv + argc });
}
#endif
