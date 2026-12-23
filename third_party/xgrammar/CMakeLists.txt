# https://github.com/mlc-ai/xgrammar (Apache-2.0). Its own CMakeLists.txt sets up the Python package, and
# needs submodules that the archive does not have; so the target is made here, with ../dlpack.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(xgrammar
    URL https://github.com/mlc-ai/xgrammar/archive/refs/tags/v0.2.9.tar.gz
    URL_HASH SHA256=a653eb2b372d4efe1ed6677b0f2be61b7606196052cc88f4c77ae0ca48f307fb
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(xgrammar)

file(GLOB_RECURSE sources "${xgrammar_SOURCE_DIR}/cpp/*.cc")
list(FILTER sources EXCLUDE REGEX "/tvm_ffi/")
add_library(tfcpp-xgrammar STATIC ${sources})
target_include_directories(tfcpp-xgrammar SYSTEM PUBLIC
    "${xgrammar_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/third_party"
    PRIVATE "${xgrammar_SOURCE_DIR}/3rdparty/picojson")
target_compile_definitions(tfcpp-xgrammar
    PUBLIC xgrammar=tfcpp_xgrammar # an application may link xgrammar too
    PRIVATE picojson=tfcpp_picojson
            XGRAMMAR_ENABLE_CPPTRACE=0
            XGRAMMAR_ENABLE_INTERNAL_CHECK=0
            XGRAMMAR_LOG_CUSTOMIZE=1) # src/grammar/grammar.cpp has the functions
if(MSVC)
    target_compile_options(tfcpp-xgrammar PRIVATE /W0 /utf-8 /bigobj)
else()
    target_compile_options(tfcpp-xgrammar PRIVATE -w)
endif()
set_target_properties(tfcpp-xgrammar PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
find_package(Threads REQUIRED)
target_link_libraries(tfcpp-xgrammar PRIVATE Threads::Threads)
