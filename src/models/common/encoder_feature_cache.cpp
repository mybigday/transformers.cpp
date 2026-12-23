#include "models/common/encoder_feature_cache.h"

#include "models/common/multimodal_model.h"
#include "transformers/error.h"
#include "utils/hash.h"
#include "utils/tensor_conversion.h"

#include <algorithm>
#include <cstring>

namespace transformers {

namespace {

using Key   = DecoderCache::Features::Key;
using Entry = DecoderCache::Features::Entry;

// The inputs of an encoder, and which part of each belongs to which thing
class Things {
public:
    Things(const Session & session, const ValueMap & given) {
        for (const auto & [name, value] : given) {
            const bool taken = std::any_of(session.inputs().begin(), session.inputs().end(), [&, n = name](const auto & in) { return in.name == n || in.name == alias(n); });
            // The mask of audio also says which features count.
            if (taken || name == "input_features_mask") values_.emplace(name, value->to_cpu());
        }
        if (!divide()) {
            ends_.clear();
            for (const auto & value : values_) ends_[value.first] = { value.second.shape().empty() ? 1 : value.second.shape()[0] };
            whole_ = true;
            count_ = 1;
        }
    }

    size_t count() const { return count_; }

    // How many run together. Graphs for patches or audio are often exported for one image or audio, whatever they say.
    size_t most() const { return values_.count("image_grid_thw") || values_.count("input_features") ? 1 : count_; }

    ValueMap part(size_t from, size_t to) const {
        ValueMap out;
        for (const auto & [name, value] : values_) {
            if (whole_ || (from == 0 && to == count_)) {
                out[name] = make_value(value);
                continue;
            }
            Shape shape   = value.shape();
            shape[axis_]  = end(name, to) - end(name, from);
            Tensor     one = Tensor::uninitialized(value.dtype(), shape);
            std::memcpy(one.data(), static_cast<const uint8_t *>(value.data()) + bytes(name, from), one.bytes());
            out[name] = make_value(std::move(one));
        }
        return out;
    }

    Key key(size_t i) const {
        Hash hash;
        // How much padding an audio has depends on the longest one.
        const auto mask   = values_.find("input_features_mask");
        size_t     frames = 0, all = 0;
        if (!whole_ && mask != values_.end() && mask->second.shape().size() == 2 && mask->second.dtype() == DType::boolean) {
            all                 = static_cast<size_t>(mask->second.shape()[1]);
            const auto * counts = mask->second.as<uint8_t>() + i * all;
            for (size_t f = 0; f < all; ++f) frames = counts[f] ? f + 1 : frames;
        }
        for (const auto & [name, value] : values_) {
            const size_t begin = whole_ ? 0 : bytes(name, i), size = whole_ ? value.bytes() : bytes(name, i + 1) - begin;
            const auto * data   = static_cast<const uint8_t *>(value.data()) + begin;
            const bool   padded = all && value.shape().size() >= 2 && value.shape()[1] == static_cast<int64_t>(all);
            hash.add(name.data(), name.size());
            for (size_t axis = whole_ ? 0 : axis_ + 1; axis < value.shape().size(); ++axis) {
                const int64_t length = padded && axis == 1 ? static_cast<int64_t>(frames) : value.shape()[axis];
                hash.add(&length, sizeof(length));
            }
            hash.add(data, padded ? size / all * frames : size);
        }
        return hash.key();
    }

private:
    static std::string alias(const std::string & name) { return name == "image_grid_thw" ? "grid_thw" : name == "image_position_ids" ? "pixel_position_ids" : name; }

    int64_t end(const std::string & name, size_t i) const { return i ? ends_.at(name)[i - 1] : 0; }
    size_t  bytes(const std::string & name, size_t i) const {
        const Tensor & value = values_.at(name);
        return value.bytes() / static_cast<size_t>(value.shape()[axis_]) * static_cast<size_t>(end(name, i));
    }

    // Whether it is known how
    bool divide() {
        const auto pixels = values_.find("pixel_values");
        for (const auto & value : values_) {
            if (value.second.count() == 0 || value.second.shape().empty()) return false;
        }
        if (values_.empty()) return false;

        if (const auto grid = values_.find("image_grid_thw"); grid != values_.end()) { // patches of all images in a row
            if (pixels == values_.end() || values_.size() != 2 || grid->second.dtype() != DType::i64 || grid->second.shape().size() != 2 || grid->second.shape()[1] != 3) return false;
            count_         = static_cast<size_t>(grid->second.shape()[0]);
            int64_t        rows = 0;
            const auto *   g    = grid->second.as<int64_t>();
            for (size_t i = 0; i < count_; ++i) {
                rows += g[3 * i] * g[3 * i + 1] * g[3 * i + 2];
                ends_["pixel_values"].push_back(rows);
                ends_["image_grid_thw"].push_back(static_cast<int64_t>(i) + 1);
            }
            return rows == pixels->second.shape()[0];
        }
        // Tiles of all images as [1, tiles, channels, height, width]; else each image has a row.
        if (pixels != values_.end() && pixels->second.shape().size() == 5 && !values_.count("image_sizes")) axis_ = 1;
        int64_t rows = 0;
        for (const auto & [name, value] : values_) {
            if (value.shape().size() <= axis_ || (axis_ == 1 && value.shape()[0] != 1) || (rows && value.shape()[axis_] != rows)) return false;
            rows = value.shape()[axis_];
        }
        count_ = static_cast<size_t>(rows);
        for (const auto & value : values_) {
            for (int64_t i = 1; i <= rows; ++i) ends_[value.first].push_back(i);
        }
        return true;
    }

    std::map<std::string, Tensor>               values_;
    std::map<std::string, std::vector<int64_t>> ends_; // of each thing, in rows
    size_t                                      axis_  = 0;
    size_t                                      count_ = 0;
    bool                                        whole_ = false;
};

// Of several audios in one batch, the shorter ones have features that mean nothing.
Tensor without_masked(const Tensor & features, const ValueMap & inputs) {
    const auto mask = inputs.find("input_features_mask");
    if (mask == inputs.end() || static_cast<int64_t>(element_count(mask->second->shape())) != features.shape()[0]) return features;
    const Tensor good = mask->second->to_cpu();
    const auto   size = static_cast<size_t>(features.shape()[1]), rows = static_cast<size_t>(std::count(good.as<uint8_t>(), good.as<uint8_t>() + good.count(), 1));
    Tensor       kept = Tensor::uninitialized(DType::f32, { static_cast<int64_t>(rows), features.shape()[1] });
    float *      to   = kept.as<float>();
    for (size_t i = 0; i < good.count(); ++i) {
        if (good.as<uint8_t>()[i]) to = std::copy_n(features.as<float>() + i * size, size, to);
    }
    return kept;
}

Tensor rows_of(const std::vector<Entry> & parts) {
    if (parts.size() == 1) return parts[0].rows;
    Shape shape = parts.at(0).rows.shape();
    shape[0]    = 0;
    for (const auto & p : parts) shape[0] += p.rows.shape()[0];
    Tensor  out = Tensor::uninitialized(DType::f32, shape);
    float * to  = out.as<float>();
    for (const auto & p : parts) to = std::copy_n(p.rows.as<float>(), p.rows.count(), to);
    return out;
}

} // namespace

Tensor encode_features(const std::shared_ptr<Model> & model, const std::string & graph, const char * name, const std::vector<ValueMap> & inputs, DecoderCache * cache) {
    const auto run = [&](const ValueMap & values) { return without_masked(features_of(run_encoder(*model, graph, values), name), values); };
    std::vector<Entry> out;
    if (!cache) {
        for (const auto & values : inputs) {
            const Things things(model->session(graph), values);
            for (size_t i = 0; i < things.count(); i += things.most()) out.push_back({ {}, run(things.part(i, i + things.most())) });
        }
        return rows_of(out);
    }
    auto & had = cache->features();
    if (had.model != model) had = { model, {} };
    const std::vector<Entry> & known = had.graphs[graph];
    for (const auto & values : inputs) {
        const Things     things(model->session(graph), values);
        std::vector<Key> keys;
        for (size_t i = 0; i < things.count(); ++i) keys.push_back(things.key(i));
        // Things that ran together are only good together: an encoder may return a number of features for each that is not known.
        const auto find = [&](size_t at) {
            const Entry * best = nullptr;
            for (const auto & e : known) {
                if (e.things.size() <= keys.size() - at && (!best || e.things.size() > best->things.size()) && std::equal(e.things.begin(), e.things.end(), keys.begin() + static_cast<std::ptrdiff_t>(at))) best = &e;
            }
            return best;
        };
        for (size_t i = 0; i < keys.size();) {
            if (const Entry * e = find(i)) {
                out.push_back(*e);
                i += e->things.size();
                continue;
            }
            size_t to = i + 1;
            while (to < keys.size() && to - i < things.most() && !find(to)) ++to;
            const auto key = keys.begin();
            out.push_back({ { key + static_cast<std::ptrdiff_t>(i), key + static_cast<std::ptrdiff_t>(to) }, run(things.part(i, to)) });
            i = to;
        }
    }
    Tensor rows       = rows_of(out);
    had.graphs[graph] = std::move(out);
    return rows;
}

} // namespace transformers
