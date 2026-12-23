# https://github.com/mackron/dr_libs (MIT-0 or public domain): reads WAV, MP3 and FLAC for `tfcpp serve`
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(dr_libs
    URL https://github.com/mackron/dr_libs/archive/dfbebc36e7a17a0f9511798c1bd77d96f0e74413.tar.gz
    URL_HASH SHA256=3b985f8c14fd34718ba209f8df265f49bdbd0800e51b6fec559e4ecfd98d2261
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(dr_libs)

add_library(tfcpp-dr_libs STATIC dr_libs.cpp)
target_include_directories(tfcpp-dr_libs SYSTEM PUBLIC "${dr_libs_SOURCE_DIR}")
if(MSVC)
    target_compile_options(tfcpp-dr_libs PRIVATE /W0)
else()
    target_compile_options(tfcpp-dr_libs PRIVATE -w -fwrapv) # broken files make numbers overflow
endif()
set_target_properties(tfcpp-dr_libs PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
