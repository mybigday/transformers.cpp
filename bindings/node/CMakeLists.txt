# With cmake-js: npm run build
cmake_minimum_required(VERSION 3.19)
project(transformers-node LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TFCPP_BUILD_TOOLS OFF CACHE BOOL "")
set(TFCPP_BUILD_TESTS OFF CACHE BOOL "")
set(TFCPP_GRAMMAR OFF CACHE BOOL "")
set(TFCPP_PINYIN OFF CACHE BOOL "")
set(TFCPP_PHONEMIS OFF CACHE BOOL "")
add_subdirectory(../.. transformers.cpp)

execute_process(COMMAND node -p "require('node-addon-api').include_dir" WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE NODE_ADDON_API OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
get_filename_component(NODE_ADDON_API "${NODE_ADDON_API}" ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

add_library(transformers-node SHARED addon.cpp ${CMAKE_JS_SRC})
set_target_properties(transformers-node PROPERTIES PREFIX "" SUFFIX ".node" CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(transformers-node PRIVATE NAPI_VERSION=8)
target_include_directories(transformers-node SYSTEM PRIVATE ${CMAKE_JS_INC} ${NODE_ADDON_API})
target_link_libraries(transformers-node PRIVATE tfcpp-c ${CMAKE_JS_LIB})
if(MSVC)
    target_link_libraries(transformers-node PRIVATE delayimp) # for /DELAYLOAD of cmake-js; only Visual Studio adds it itself
endif()
if(APPLE)
    target_link_options(transformers-node PRIVATE -undefined dynamic_lookup)
elseif(UNIX)
    # Symbols of the static libraries must not meet those of other addons, such as another copy of PCRE2.
    target_link_options(transformers-node PRIVATE -Wl,--exclude-libs,ALL)
elseif(MSVC AND CMAKE_JS_NODELIB_DEF AND CMAKE_JS_NODELIB_TARGET)
    execute_process(COMMAND ${CMAKE_AR} /def:${CMAKE_JS_NODELIB_DEF} /out:${CMAKE_JS_NODELIB_TARGET} ${CMAKE_STATIC_LINKER_FLAGS})
endif()
