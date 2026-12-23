# https://github.com/yhirose/cpp-httplib (MIT), one header: HTTP for `tfcpp serve`. Without TLS and compression.
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(cpp_httplib
    URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.72.0.tar.gz
    URL_HASH SHA256=9de44ef21c61ed0ab09d2f3d3ee31fb3d51b7c2926c6da4623f409df8ba2f510
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(cpp_httplib)

add_library(tfcpp-httplib INTERFACE)
target_include_directories(tfcpp-httplib SYSTEM INTERFACE "${cpp_httplib_SOURCE_DIR}")
find_package(Threads REQUIRED)
target_link_libraries(tfcpp-httplib INTERFACE Threads::Threads)
if(WIN32)
    target_compile_definitions(tfcpp-httplib INTERFACE _WIN32_WINNT=0x0A00 NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(tfcpp-httplib INTERFACE ws2_32)
endif()
