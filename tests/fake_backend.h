#pragma once

#include "check.h"
#include "transformers/backend.h"
#include "transformers/stop.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <map>

// A backend whose graphs are functions, so that tests need no runtime and no real model.

namespace transformers {

inline ValueInfo info(const std::string & name, DType dtype, Shape shape, std::optional<Quantization> quantization = std::nullopt) {
    ValueInfo v;
    v.name         = name;
    v.dtype        = dtype;
    v.shape        = std::move(shape);
    v.quantization = quantization;
    return v;
}

struct Graph {
    std::vector<ValueInfo>                    inputs, outputs;
    std::function<ValueMap(const ValueMap &)> run;
};

class FakeSession final : public Session {
public:
    explicit FakeSession(Graph graph) : graph_(std::move(graph)) {}
    const std::vector<ValueInfo> & inputs() const override { return graph_.inputs; }
    const std::vector<ValueInfo> & outputs() const override { return graph_.outputs; }
    ValueMap                       run(const ValueMap & feeds, const std::vector<std::string> &) override {
        throw_if_stopped();
        for (const auto & in : graph_.inputs) {
            const auto it = feeds.find(in.name);
            CHECK(it != feeds.end() && it->second->dtype() == in.dtype && it->second->shape().size() == in.shape.size());
            for (size_t i = 0; i < in.shape.size(); ++i) CHECK(in.shape[i] < 0 || in.shape[i] == it->second->shape()[i]);
        }
        return graph_.run(feeds);
    }

private:
    Graph graph_;
};

class FakeBackend final : public Backend {
public:
    std::map<std::string, Graph> graphs; // by the name of the file, without the directory
    std::string                  extension = ".onnx";

    std::string              graph_extension() const override { return extension; }
    std::string              name() const override { return "fake"; }
    std::string              version() const override { return "0"; }
    std::unique_ptr<Session> load(const ModelSource & source, const std::string & file, const SessionOptions &) override {
        source.get(file);
        return std::make_unique<FakeSession>(graphs.at(std::filesystem::path(file).stem().string()));
    }
};

} // namespace transformers

inline void write(const std::filesystem::path & path, const std::string & text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}
