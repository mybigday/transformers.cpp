#include "utils/tensor_conversion.h"

#include "math/kernels.h"
#include "math/quantize.h"
#include "transformers/error.h"
#include "transformers/model.h"

#include <algorithm>

namespace transformers {

Tensor view(const Tensor & from, Shape shape, size_t begin) {
    auto * data = static_cast<uint8_t *>(const_cast<void *>(from.data())) + begin * dtype_size(from.dtype());
    return Tensor(from.dtype(), std::move(shape), data, std::make_shared<Tensor>(from));
}

void to_float(DType dtype, const void * from, size_t n, const std::optional<Quantization> & quantization, float * out) {
    const auto dequantize = [&](const auto * x) { math::dequantize(x, n, quantization->scale, quantization->zero_point, out); };
    if (dtype == DType::f32) return static_cast<void>(std::copy_n(static_cast<const float *>(from), n, out));
    if (dtype == DType::f16) return math::available_kernels().front()->half_to_float(static_cast<const uint16_t *>(from), n, out);
    if (dtype == DType::f64) return static_cast<void>(std::transform(static_cast<const double *>(from), static_cast<const double *>(from) + n, out, [](double d) { return static_cast<float>(d); }));
    if (quantization) {
        if (dtype == DType::u8) return dequantize(static_cast<const uint8_t *>(from));
        if (dtype == DType::i8) return dequantize(static_cast<const int8_t *>(from));
        if (dtype == DType::u16) return dequantize(static_cast<const uint16_t *>(from));
        if (dtype == DType::i16) return dequantize(static_cast<const int16_t *>(from));
    }
    throw Error(std::string("expected a tensor of real numbers, got ") + dtype_name(dtype) + (quantization ? "" : " without a scale"));
}

Tensor to_float(const Value & value, const std::optional<Quantization> & quantization) {
    const Tensor in = value.to_cpu();
    if (in.dtype() == DType::f32) return in;
    Tensor out = Tensor::uninitialized(DType::f32, in.shape());
    to_float(in.dtype(), in.data(), in.count(), quantization, out.as<float>());
    return out;
}

Tensor from_float(const ValueInfo & input, Shape shape, const float * values) {
    Tensor       out = Tensor::uninitialized(input.dtype, std::move(shape));
    const size_t n   = out.count();
    const auto   quantize = [&](auto * to) { math::quantize(values, n, input.quantization->scale, input.quantization->zero_point, to); };
    if (input.dtype == DType::f32) {
        std::copy_n(values, n, out.as<float>());
    } else if (input.dtype == DType::f16) {
        math::float_to_half(values, n, out.as<uint16_t>());
    } else if (!input.quantization) {
        throw Error("the input '" + input.name + "' is " + dtype_name(input.dtype) + ", and the graph does not say which real numbers these stand for");
    } else if (input.dtype == DType::u8) {
        quantize(out.as<uint8_t>());
    } else if (input.dtype == DType::i8) {
        quantize(out.as<int8_t>());
    } else if (input.dtype == DType::u16) {
        quantize(out.as<uint16_t>());
    } else if (input.dtype == DType::i16) {
        quantize(out.as<int16_t>());
    } else {
        throw Error("the input '" + input.name + "' cannot hold real numbers as " + dtype_name(input.dtype));
    }
    return out;
}

namespace {

template <typename T> Tensor converted(DType dtype, Shape shape, const std::vector<int64_t> & values) {
    std::vector<T> out;
    out.reserve(values.size());
    for (const int64_t v : values) out.push_back(static_cast<T>(v));
    return Tensor::from(dtype, std::move(shape), out);
}

} // namespace

Tensor to_integers(DType dtype, Shape shape, const std::vector<int64_t> & values) {
    if (dtype == DType::i64) return Tensor::from(dtype, std::move(shape), values);
    if (dtype == DType::i32) return converted<int32_t>(dtype, std::move(shape), values);
    if (dtype == DType::boolean) return converted<uint8_t>(dtype, std::move(shape), values);
    if (dtype == DType::f32) return converted<float>(dtype, std::move(shape), values);
    throw Error(std::string("a model input for whole numbers has the type ") + dtype_name(dtype));
}

} // namespace transformers
