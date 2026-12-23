#pragma once

#include "transformers/error.h"
#include "transformers/source.h"
#include "utils/flatbuffer.h"

// The fields of the FlatBuffers schema of TensorFlow Lite models
namespace transformers::tflite {

using flatbuffer::Buffer;
using flatbuffer::Table;
using flatbuffer::Vector;

constexpr uint32_t kOperatorCodes = 1, kSubgraphs = 2, kModelBuffers = 4, kSignatures = 7; // of Model
constexpr uint32_t kOldCode = 0, kCustomCode = 1, kCode = 3;                     // of OperatorCode
constexpr uint32_t kSignatureInputs = 0, kSignatureOutputs = 1, kSignatureGraph = 4; // of SignatureDef
constexpr uint32_t kMapName = 0, kMapTensor = 1;                                 // of TensorMap
constexpr uint32_t kTensors = 0, kGraphInputs = 1, kGraphOutputs = 2, kOperators = 3; // of SubGraph
constexpr uint32_t kShape = 0, kType = 1, kTensorBuffer = 2, kTensorName = 3, kQuantization = 4, kOpenShape = 7, kExternal = 10; // of Tensor
constexpr uint32_t kScale = 2, kZeroPoint = 3;                                   // of QuantizationParameters
constexpr uint32_t kOpcode = 0, kInputs = 1, kCustom = 5, kKind2 = 11, kMore = 12; // of Operator
constexpr uint32_t kAttributes = 2;                                              // of StableHLOCompositeOptions
constexpr uint32_t kData = 0, kDataOffset = 1, kDataSize = 2;                    // of Buffer
constexpr int      kReshape = 22, kFloat32 = 0, kInt32 = 2, kInt64 = 4, kComposite = 21;
constexpr uint32_t kGroups = 8, kBuffers = 9;                                    // of Model
constexpr uint32_t kId = 0, kGroup = 1, kOffset = 2, kLength = 3, kPacking = 4; // of ExternalBuffer

inline Buffer bytes_of(const Blob & model) {
    if (!model.data()) throw Error("the model is not in memory");
    return Buffer(model.data(), static_cast<size_t>(model.size()));
}

} // namespace transformers::tflite
