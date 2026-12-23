# https://github.com/software-mansion-labs/Phonemis and Verbalis (MIT). Its own CMakeLists.txt makes everything that
# links it need AVX2, so the target is made here.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(phonemis
    URL https://github.com/software-mansion-labs/Phonemis/archive/refs/tags/v0.4.0.tar.gz
    URL_HASH SHA256=4f172924c8f9b7a91449a999f68ccf5cabfde11a10b430aab8177db2af2f52f1
    SOURCE_SUBDIR none)
FetchContent_Declare(verbalis
    URL https://github.com/software-mansion-labs/Verbalis/archive/refs/tags/v0.1.1.tar.gz
    URL_HASH SHA256=cdde66266683c2ce57a0e83f00d04ed804b6fb82f245cba84b0ab9a2483853c5
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(phonemis verbalis)

file(GLOB_RECURSE sources "${phonemis_SOURCE_DIR}/src/phonemis/*.cpp" "${verbalis_SOURCE_DIR}/cpp/src/*.cpp")
list(FILTER sources EXCLUDE REGEX "/main\\.cpp$")
add_library(tfcpp-phonemis STATIC ${sources})
target_compile_features(tfcpp-phonemis PUBLIC cxx_std_20)
target_include_directories(tfcpp-phonemis
    SYSTEM PUBLIC "${phonemis_SOURCE_DIR}/src" "${verbalis_SOURCE_DIR}/cpp/include"
    PRIVATE "${phonemis_SOURCE_DIR}/src/third-party" "${verbalis_SOURCE_DIR}/cpp/src")
# Some files use int64_t without <cstdint>
if(MSVC)
    target_compile_options(tfcpp-phonemis PRIVATE /W0 /utf-8 /bigobj PUBLIC /FIcstdint)
else()
    target_compile_options(tfcpp-phonemis PRIVATE -w PUBLIC "SHELL:-include cstdint")
endif()
if(EMSCRIPTEN)
    target_compile_options(tfcpp-phonemis PRIVATE -msimd128)
endif()
set_target_properties(tfcpp-phonemis PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
find_package(Threads REQUIRED)
target_link_libraries(tfcpp-phonemis PRIVATE Threads::Threads)
