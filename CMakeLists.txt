cmake_minimum_required(VERSION 3.18)
project(transformers.cpp VERSION 0.0.3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}" TFCPP_TOP_LEVEL)
if(EMSCRIPTEN)
    set(TFCPP_NATIVE OFF)
else()
    set(TFCPP_NATIVE ON)
endif()
option(TFCPP_WERROR "Treat warnings as errors" OFF)
set(CMAKE_COMPILE_WARNING_AS_ERROR ${TFCPP_WERROR})
option(TFCPP_BACKEND_ORT "Build the ONNX Runtime backend" ${TFCPP_NATIVE})
option(TFCPP_BACKEND_LITERT "Build the LiteRT backend" ${TFCPP_NATIVE})
option(TFCPP_PIPELINES "Build the tokenizer and the pipelines" ON)
option(TFCPP_GRAMMAR "Build transformers::grammar, for structured output" ${TFCPP_PIPELINES})
option(TFCPP_PINYIN "Build pinyin(), of transformers::phonemizers" ${TFCPP_PIPELINES})
if("cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    option(TFCPP_PHONEMIS "Build phonemis(), of transformers::phonemizers; needs C++20" ${TFCPP_PIPELINES})
else()
    option(TFCPP_PHONEMIS "Build phonemis(), of transformers::phonemizers; needs C++20" OFF)
endif()
option(TFCPP_BUILD_TOOLS "Build the tfcpp command line tool" ${TFCPP_TOP_LEVEL})
if(TFCPP_BUILD_TOOLS AND TFCPP_PIPELINES AND TFCPP_NATIVE)
    option(TFCPP_SERVER "Build `tfcpp serve`, an HTTP server" ON)
else()
    set(TFCPP_SERVER OFF)
endif()
option(TFCPP_BINDING_C "Build tfcpp-c, the C interface" ${TFCPP_NATIVE})
option(TFCPP_BUILD_TESTS "Build the tests" ${TFCPP_TOP_LEVEL})

add_library(transformers STATIC
    src/core/stop.cpp
    src/core/tensor.cpp
    src/math/block_quantize.cpp
    src/onnx/device_graphs.cpp
    src/onnx/ep_context.cpp
    src/onnx/external_data.cpp
    src/onnx/graph_values.cpp
    src/onnx/in_place_caches.cpp
    src/onnx/main_graph.cpp
    src/onnx/optimize.cpp
    src/onnx/proto.cpp
    src/onnx/quantization.cpp
    src/onnx/rewrites/attention_fusion.cpp
    src/onnx/rewrites/last_position_logits.cpp
    src/onnx/rewrites/linear_attention_fusion.cpp
    src/onnx/rewrites/lm_head_quantization.cpp
    src/onnx/rewrites/matmul_accuracy_level.cpp
    src/onnx/rewrites/rotary_embedding.cpp
    src/onnx/rewrites/causal_mask.cpp
    src/onnx/rewrites/transposed_weights.cpp
    src/source/blob_samples.cpp
    src/source/graph_formats.cpp
    src/source/gtuf.cpp
    src/source/litertlm.cpp
    src/source/select_dtypes.cpp
    src/source/sentencepiece_to_json.cpp
    src/source/source.cpp
    src/tflite/cache_length.cpp
    src/tflite/external_weights.cpp
    src/tflite/open_shapes.cpp
    src/tflite/operators.cpp
    src/tflite/quantization.cpp
    src/utils/atomic_file.cpp
    src/utils/inflate.cpp
    third_party/sha256/sha256.c)
add_library(transformers::transformers ALIAS transformers)
target_include_directories(transformers
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
    PRIVATE src)
target_include_directories(transformers SYSTEM PRIVATE third_party)
if(MSVC)
    target_compile_options(transformers PRIVATE /W3 /utf-8)
else()
    target_compile_options(transformers PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
endif()

# Each layer is a target of its own: transformers (sources, tensors, backends), the tokenizer, and
# the pipelines.
if(TFCPP_PIPELINES)
    include(cmake/dependencies.cmake)
    include(cmake/registration.cmake)
    # A new file is picked up by itself; see src/core/register.h.
    file(GLOB_RECURSE tokenizer_sources RELATIVE "${PROJECT_SOURCE_DIR}" CONFIGURE_DEPENDS src/tokenizer/*.cpp src/utils/unicode.cpp)
    file(GLOB_RECURSE pipeline_sources RELATIVE "${PROJECT_SOURCE_DIR}" CONFIGURE_DEPENDS src/math/*.cpp src/models/*.cpp src/pipeline/*.cpp src/processor/*.cpp src/utils/safetensors.cpp src/utils/tensor_conversion.cpp)
    list(REMOVE_ITEM pipeline_sources src/math/block_quantize.cpp) # in transformers

    add_subdirectory(third_party/jinja)

    add_library(transformers-tokenizer STATIC ${tokenizer_sources})
    tfcpp_add_registration(transformers-tokenizer transformers::tokenizer ${tokenizer_sources})
    add_library(transformers::tokenizer ALIAS transformers-tokenizer)
    target_include_directories(transformers-tokenizer PRIVATE src)
    target_include_directories(transformers-tokenizer SYSTEM PRIVATE third_party)
    target_link_libraries(transformers-tokenizer PUBLIC transformers PRIVATE pcre2-8-static utf8proc tfcpp-jinja)

    add_library(transformers-pipelines STATIC ${pipeline_sources})
    tfcpp_add_registration(transformers-pipelines transformers ${pipeline_sources})
    if(MSVC)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64" AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
            set_source_files_properties(src/math/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
        endif()
    else()
        set(kernel_flags -O3 -ffp-contract=fast -fno-math-errno)
        if(EMSCRIPTEN)
            list(APPEND kernel_flags -msimd128) # as onnxruntime-web, which needs it too
        endif()
        set_source_files_properties(src/math/kernels.cpp src/math/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "${kernel_flags}")
    endif()
    add_library(transformers::pipelines ALIAS transformers-pipelines)
    target_include_directories(transformers-pipelines PRIVATE src)
    target_include_directories(transformers-pipelines SYSTEM PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party>) # json.hpp, in model.h
    target_link_libraries(transformers-pipelines PUBLIC transformers-tokenizer)

    set(targets transformers-tokenizer transformers-pipelines)
    if(TFCPP_GRAMMAR)
        add_subdirectory(third_party/xgrammar)
        add_library(transformers-grammar STATIC src/grammar/grammar.cpp)
        add_library(transformers::grammar ALIAS transformers-grammar)
        target_link_libraries(transformers-grammar PUBLIC transformers-pipelines PRIVATE tfcpp-xgrammar)
        list(APPEND targets transformers-grammar)
    endif()

    add_library(transformers-phonemizers STATIC src/phonemizer/chinese_and_words.cpp src/phonemizer/pinyin.cpp src/phonemizer/phonemis.cpp)
    add_library(transformers::phonemizers ALIAS transformers-phonemizers)
    target_include_directories(transformers-phonemizers PRIVATE src)
    target_link_libraries(transformers-phonemizers PUBLIC transformers-pipelines)
    list(APPEND targets transformers-phonemizers)
    if(TFCPP_PINYIN)
        add_subdirectory(third_party/cpp-pinyin)
        target_link_libraries(transformers-phonemizers PRIVATE tfcpp-pinyin)
        target_compile_definitions(transformers-phonemizers PRIVATE TFCPP_PINYIN)
    endif()
    if(TFCPP_PHONEMIS)
        add_subdirectory(third_party/phonemis)
        target_link_libraries(transformers-phonemizers PRIVATE tfcpp-phonemis)
        target_compile_definitions(transformers-phonemizers PRIVATE TFCPP_PHONEMIS)
    endif()

    foreach(target ${targets})
        if(MSVC)
            target_compile_options(${target} PRIVATE /W3 /utf-8)
        else()
            target_compile_options(${target} PRIVATE -Wall -Wextra)
        endif()
    endforeach()
endif()

if(EMSCRIPTEN)
    add_subdirectory(bindings/web)
    return()
endif()

target_sources(transformers PRIVATE src/source/extract.cpp src/source/mapped_file.cpp)
if(TFCPP_BACKEND_ORT)
    target_sources(transformers PRIVATE src/backend/ort/ort_backend.cpp)
    target_include_directories(transformers SYSTEM PRIVATE third_party/onnxruntime/include)
    target_link_libraries(transformers PRIVATE ${CMAKE_DL_LIBS})
endif()
if(TFCPP_BACKEND_LITERT)
    target_sources(transformers PRIVATE src/backend/litert/litert_backend.cpp)
    target_include_directories(transformers SYSTEM PRIVATE third_party/litert/include)
    target_link_libraries(transformers PRIVATE ${CMAKE_DL_LIBS})
endif()

if(TFCPP_BINDING_C AND TFCPP_PIPELINES)
    add_subdirectory(bindings/c)
endif()

if(TFCPP_BUILD_TOOLS)
    add_executable(tfcpp tools/tfcpp.cpp)
    target_link_libraries(tfcpp PRIVATE transformers)
    target_include_directories(tfcpp SYSTEM PRIVATE third_party)
    if(TFCPP_SERVER)
        add_subdirectory(third_party/cpp-httplib)
        if(NOT TARGET tfcpp-dr_libs)
            add_subdirectory(third_party/dr_libs)
            add_subdirectory(third_party/stb)
        endif()
        add_library(tfcpp-server STATIC
            tools/serve/media.cpp tools/serve/openai_format.cpp tools/serve/responses.cpp tools/serve/saved_chats.cpp tools/serve/serve_command.cpp tools/serve/served_model.cpp tools/serve/server.cpp tools/serve/voices.cpp)
        target_include_directories(tfcpp-server PUBLIC tools/serve PRIVATE src)
        target_link_libraries(tfcpp-server PUBLIC transformers-pipelines transformers-phonemizers tfcpp-httplib PRIVATE tfcpp-dr_libs tfcpp-stb)
        target_compile_definitions(tfcpp-server PRIVATE
            $<$<BOOL:${TFCPP_BACKEND_ORT}>:TFCPP_SERVE_ORT> $<$<BOOL:${TFCPP_BACKEND_LITERT}>:TFCPP_SERVE_LITERT> $<$<BOOL:${TFCPP_GRAMMAR}>:TFCPP_SERVE_GRAMMAR>)
        if(TFCPP_GRAMMAR)
            target_link_libraries(tfcpp-server PRIVATE transformers-grammar)
        endif()
        if(MSVC)
            target_compile_options(tfcpp-server PRIVATE /W3 /utf-8 /bigobj)
            target_compile_definitions(tfcpp-server PRIVATE _CRT_SECURE_NO_WARNINGS) # getenv()
        else()
            target_compile_options(tfcpp-server PRIVATE -Wall -Wextra)
        endif()
        target_link_libraries(tfcpp PRIVATE tfcpp-server)
        target_compile_definitions(tfcpp PRIVATE TFCPP_SERVER)
    endif()
    if(MINGW)
        target_link_options(tfcpp PRIVATE -static -municode)
    endif()
endif()

if(TFCPP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
