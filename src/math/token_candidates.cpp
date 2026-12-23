#include "math/token_candidates.h"

#include "transformers/error.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace transformers::math {

namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();

// Ties are broken by id, so that results do not depend on the standard library.
const auto by_logit = [](const auto & a, const auto & b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
const auto by_key   = [](const auto & a, const auto & b) { return a.key != b.key ? a.key < b.key : a.id < b.id; };
const auto by_id    = [](const auto & a, const auto & b) { return a.id < b.id; };

} // namespace

void Candidates::reset(float * logits, size_t count) {
    logits_ = logits;
    count_  = count;
    listed_ = false;
    high_   = kernels_.max(logits, count);
    if (!std::isfinite(high_)) {
        throw Error(high_ > 0 ? "the model returned infinite logits" : "no token is possible: the model returned no numbers, or the logits processors rule out every token");
    }
}

void Candidates::temperature(double t) {
    const float by = static_cast<float>(t);
    if (listed_) {
        for (auto & i : items_) i.logit /= by;
    } else {
        kernels_.divide(logits_, count_, by);
    }
    high_ /= by;
    if (!std::isfinite(high_)) throw Error("the temperature is too low for these logits; for the most likely tokens, set do_sample to false");
}

void Candidates::materialize(float threshold) {
    found_.resize(count_);
    const size_t n = kernels_.at_least(logits_, count_, threshold, found_.data());
    items_.clear();
    items_.reserve(n);
    for (size_t i = 0; i < n; ++i) items_.push_back({ logits_[found_[i]], found_[i], 0 });
    listed_ = true;
}

void Candidates::keep_above(double threshold) {
    // A float at or above the exact threshold.
    float t = static_cast<float>(std::min(threshold, static_cast<double>(high_)));
    if (static_cast<double>(t) < threshold && t < high_) t = std::nextafter(t, kInfinity);
    if (!listed_) return materialize(std::max(t, -std::numeric_limits<float>::max()));
    items_.erase(std::remove_if(items_.begin(), items_.end(), [&](const Item & i) { return !(i.logit >= t); }), items_.end());
}

void Candidates::top_k(size_t k) {
    k = std::max<size_t>(k, 1);
    if (listed_) {
        if (k >= items_.size()) return;
        std::nth_element(items_.begin(), items_.begin() + static_cast<std::ptrdiff_t>(k - 1), items_.end(), by_logit);
        return keep_above(static_cast<double>(items_[k - 1].logit));
    }
    if (k >= count_) return;
    // The threshold rises as better tokens are found, so that soon almost none are looked at twice.
    constexpr size_t kPart     = 4096;
    float            threshold = -std::numeric_limits<float>::max();
    size_t           limit     = 2 * k + kPart / 4;
    found_.resize(std::max(found_.size(), std::min(kPart, count_)));
    items_.clear();
    const auto shrink = [&] {
        std::nth_element(items_.begin(), items_.begin() + static_cast<std::ptrdiff_t>(k - 1), items_.end(), by_logit);
        threshold = items_[k - 1].logit;
        items_.erase(std::remove_if(items_.begin(), items_.end(), [&](const Item & i) { return i.logit < threshold; }), items_.end());
        limit = std::max(limit, 2 * items_.size()); // when many are equal
    };
    for (size_t at = 0; at < count_; at += kPart) {
        const size_t n = kernels_.at_least(logits_ + at, std::min(kPart, count_ - at), threshold, found_.data());
        for (size_t i = 0; i < n; ++i) items_.push_back({ logits_[at + found_[i]], static_cast<uint32_t>(at + found_[i]), 0 });
        if (items_.size() >= limit) shrink();
    }
    if (items_.size() > k) shrink();
    listed_ = true;
}

void Candidates::min_p(double p) {
    if (p > 0) keep_above(static_cast<double>(high_) + std::log(p));
}

double Candidates::mass() {
    double sum = 0;
    if (listed_) {
        for (const auto & i : items_) sum += std::exp(static_cast<double>(i.logit) - static_cast<double>(high_));
    } else {
        blocks_.resize((count_ + kBlock - 1) / kBlock);
        kernels_.mass(logits_, count_, high_, blocks_.data());
        for (const double b : blocks_) sum += b;
    }
    if (!std::isfinite(sum)) throw Error("the model returned logits that are not numbers");
    return sum;
}

double Candidates::moment() {
    if (!listed_) return kernels_.moment(logits_, count_, high_);
    double sum = 0;
    for (const auto & i : items_) {
        const double d = static_cast<double>(i.logit) - static_cast<double>(high_);
        sum += std::exp(d) * d;
    }
    return sum;
}

// Keeps items in the order of their keys as long as those before have less than p of the total. Sorts only as
// many as it needs. With `ties`, items with the key of the last one stay too.
void Candidates::nucleus(double p, double total, bool ties) {
    const double target = p * total;
    double       sum    = 0;
    size_t       kept = 0, sorted = 0;
    for (size_t part = 64; kept == sorted && sorted < items_.size(); part *= 4) {
        const auto   from = items_.begin() + static_cast<std::ptrdiff_t>(sorted);
        const size_t n    = std::min(part, items_.size() - sorted);
        const auto   to   = from + static_cast<std::ptrdiff_t>(n);
        if (to != items_.end()) std::nth_element(from, to, items_.end(), by_key);
        std::sort(from, to, by_key);
        sorted += n;
        while (kept < sorted && (kept == 0 || sum < target)) {
            sum += std::exp(static_cast<double>(items_[kept].logit) - static_cast<double>(high_));
            ++kept;
        }
    }
    if (ties && kept < items_.size()) {
        const float last = items_[kept - 1].key;
        const auto  end  = std::partition(items_.begin() + static_cast<std::ptrdiff_t>(kept), items_.end(), [&](const Item & i) { return i.key == last; });
        std::sort(items_.begin() + static_cast<std::ptrdiff_t>(kept), end, by_id);
        kept = static_cast<size_t>(end - items_.begin());
    }
    items_.resize(kept);
}

void Candidates::top_p(double p) {
    if (p >= 1) return;
    const double total = mass();
    if (!listed_) {
        // All tokens below this logit have less than 1 - p together, so the nucleus ends before them.
        materialize(static_cast<float>(static_cast<double>(high_) + std::log((1 - p) * total / static_cast<double>(count_)) - 1e-3));
    }
    for (auto & i : items_) i.key = -i.logit;
    nucleus(p, total, false);
}

void Candidates::typical_p(double p) {
    if (p >= 1) return;
    // The information of a token is log(total) - logit, and the entropy is the mean of that, so the
    // difference is only that of the logit and the mean logit.
    const double total = mass(), mean = static_cast<double>(high_) + moment() / total;
    if (!listed_) materialize(-std::numeric_limits<float>::max());
    for (auto & i : items_) i.key = static_cast<float>(std::abs(static_cast<double>(i.logit) - mean));
    nucleus(p, total, true);
    high_ = -kInfinity; // the most likely token may be gone
    for (const auto & i : items_) high_ = std::max(high_, i.logit);
}

void Candidates::epsilon(double p) {
    if (p > 0) keep_above(static_cast<double>(high_) + std::log(mass()) + std::log(p));
}

void Candidates::eta(double p) {
    if (p <= 0) return;
    const double total = mass(), entropy = std::log(total) - moment() / total;
    keep_above(static_cast<double>(high_) + std::log(total) + std::log(std::min(p, std::sqrt(p) * std::exp(-entropy))));
}

uint32_t Candidates::draw(double u) {
    double rest = u * mass();
    if (listed_) {
        // In an order that is always the same.
        std::sort(items_.begin(), items_.end(), by_logit);
        for (const auto & i : items_) {
            rest -= std::exp(static_cast<double>(i.logit) - static_cast<double>(high_));
            if (rest < 0) return i.id;
        }
        return items_.front().id; // u was within a rounding error of 1
    }
    for (size_t b = 0; b < blocks_.size(); ++b) {
        if (rest >= blocks_[b]) {
            rest -= blocks_[b];
            continue;
        }
        const size_t from = b * kBlock, to = std::min(from + kBlock, count_);
        uint32_t     last = 0;
        for (size_t i = from; i < to; ++i) {
            const double d = static_cast<double>(logits_[i]) - static_cast<double>(high_);
            if (d < -87) continue; // as in the kernel
            last = static_cast<uint32_t>(i);
            rest -= std::exp(d);
            if (rest < 0) break;
        }
        return last;
    }
    return most_likely();
}

uint32_t Candidates::most_likely() const {
    if (listed_) return std::min_element(items_.begin(), items_.end(), by_logit)->id;
    return static_cast<uint32_t>(std::find(logits_, logits_ + count_, high_) - logits_);
}

std::vector<uint32_t> Candidates::ids() const {
    std::vector<uint32_t> out;
    if (listed_) {
        for (const auto & i : items_) out.push_back(i.id);
        std::sort(out.begin(), out.end());
    } else {
        for (size_t i = 0; i < count_; ++i) {
            if (logits_[i] > -kInfinity) out.push_back(static_cast<uint32_t>(i));
        }
    }
    return out;
}

} // namespace transformers::math
