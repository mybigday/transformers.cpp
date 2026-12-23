# https://github.com/nothings/stb (MIT or public domain): reads images for `tfcpp serve`
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(stb
    URL https://github.com/nothings/stb/archive/21866938dc8288aec83f31bb02e655a0d3847cd7.tar.gz
    URL_HASH SHA256=53acae7521c3456309e5ca44a738819040e2c458b1a8e808d2950abbea5e146c
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(stb)

add_library(tfcpp-stb STATIC stb.cpp)
target_include_directories(tfcpp-stb SYSTEM PUBLIC "${stb_SOURCE_DIR}")
if(MSVC)
    target_compile_options(tfcpp-stb PRIVATE /W0)
else()
    target_compile_options(tfcpp-stb PRIVATE -w -fwrapv) # broken files make numbers overflow
endif()
set_target_properties(tfcpp-stb PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
