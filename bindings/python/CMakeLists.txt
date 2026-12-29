# With scikit-build-core: pip install .
cmake_minimum_required(VERSION 3.19)
project(transformers-python LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TFCPP_BUILD_TOOLS OFF CACHE BOOL "")
set(TFCPP_BUILD_TESTS OFF CACHE BOOL "")
set(TFCPP_GRAMMAR OFF CACHE BOOL "")
set(TFCPP_PINYIN OFF CACHE BOOL "")
set(TFCPP_PHONEMIS OFF CACHE BOOL "")
set(TFCPP_BINDING_C_SHARED ON CACHE BOOL "")
add_subdirectory(../.. transformers.cpp)

install(TARGETS tfcpp-c RUNTIME DESTINATION transformers_cpp LIBRARY DESTINATION transformers_cpp)
