# Used by the tokenizer. To build offline, set FETCHCONTENT_SOURCE_DIR_PCRE2 and
# FETCHCONTENT_SOURCE_DIR_UTF8PROC to unpacked copies.
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(pcre2
    URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.50/pcre2-10.50.tar.gz
    URL_HASH SHA256=6b82c13aec938cc8187e31d067277160ebd2262524c3ecd2dbf392511d623e4d)
FetchContent_Declare(utf8proc
    URL https://github.com/JuliaStrings/utf8proc/releases/download/v2.12.0/utf8proc-2.12.0.tar.gz
    URL_HASH SHA256=a393fbef160835fb315bc3e91ba8d86f7a73a7cec9e6198b6c60b848b498bfeb)

function(tfcpp_fetch_dependencies)
    set(BUILD_SHARED_LIBS OFF)
    set(CMAKE_COMPILE_WARNING_AS_ERROR OFF)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    FetchContent_MakeAvailable(pcre2 utf8proc)
endfunction()
tfcpp_fetch_dependencies()
