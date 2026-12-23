# https://github.com/wolfgitpr/cpp-pinyin (Apache-2.0). Its dictionaries are CC BY-SA 4.0, so they are not compiled in.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(cpp_pinyin
    URL https://github.com/wolfgitpr/cpp-pinyin/archive/refs/tags/v2.0.0.tar.gz
    URL_HASH SHA256=f2b96e5891f6c0626bb2bee532ddd02b21060b2e86b11f3db7169bf09abe053a
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(cpp_pinyin)
set(TFCPP_PINYIN_DICTIONARY "${cpp_pinyin_SOURCE_DIR}/data/dialects/mandarin" CACHE INTERNAL "The dictionary for pinyin()")

file(GLOB_RECURSE sources "${cpp_pinyin_SOURCE_DIR}/src/*.cpp")
list(FILTER sources EXCLUDE REGEX "/c_api_[a-z_]+\\.cpp$")
add_library(tfcpp-pinyin STATIC ${sources})
target_include_directories(tfcpp-pinyin
    SYSTEM PUBLIC "${cpp_pinyin_SOURCE_DIR}/include"
    PRIVATE "${cpp_pinyin_SOURCE_DIR}/src" "${cpp_pinyin_SOURCE_DIR}/src/dict" "${cpp_pinyin_SOURCE_DIR}/src/toneUtil")
target_compile_definitions(tfcpp-pinyin PUBLIC CPP_PINYIN2_STATIC PRIVATE CPP_PINYIN2_LIBRARY)
if(MSVC)
    target_compile_options(tfcpp-pinyin PRIVATE /W0 /utf-8)
else()
    target_compile_options(tfcpp-pinyin PRIVATE -w)
endif()
set_target_properties(tfcpp-pinyin PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
