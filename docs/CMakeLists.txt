# The website with the guides and the API reference, which is made of the comments in include/ and in bindings/web/transformers.d.mts:
#
#   cmake -S docs -B build-docs && cmake --build build-docs      # then open build-docs/html/index.html
#
# Needs Doxygen 1.12 or later, and Node.js for the JavaScript part.
cmake_minimum_required(VERSION 3.24)
project(transformers-docs LANGUAGES NONE)

find_package(Doxygen 1.12 REQUIRED)
find_program(NPX npx REQUIRED)

include(FetchContent)
FetchContent_Declare(doxygen_awesome URL https://github.com/jothepro/doxygen-awesome-css/archive/refs/tags/v2.5.0.tar.gz URL_HASH SHA256=959b6e9369a0f5c7c0a9beba34b18a02bc5e788e68f6733975908f133a784dd5)
FetchContent_MakeAvailable(doxygen_awesome)

get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
configure_file(site/Doxyfile.in Doxyfile @ONLY)

# The layout of this version of Doxygen, with the menu of site/menu.xml
get_target_property(DOXYGEN Doxygen::doxygen IMPORTED_LOCATION)
execute_process(COMMAND "${DOXYGEN}" -l "${CMAKE_CURRENT_BINARY_DIR}/layout.xml" COMMAND_ERROR_IS_FATAL ANY)
file(READ "${CMAKE_CURRENT_BINARY_DIR}/layout.xml" layout)
file(READ site/menu.xml menu)
string(REGEX REPLACE "  <navindex>.*</navindex>\n" "${menu}" layout "${layout}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/layout.xml" "${layout}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS site/menu.xml)

add_custom_target(cpp ALL COMMAND Doxygen::doxygen "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile" WORKING_DIRECTORY "${ROOT}" VERBATIM)
add_custom_target(js ALL
    COMMAND "${NPX}" --yes --package typescript@6.0 --package typedoc@0.28.20 typedoc --options "${CMAKE_CURRENT_SOURCE_DIR}/site/typedoc.json" --out "${CMAKE_CURRENT_BINARY_DIR}/html/js"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" VERBATIM)
add_dependencies(js cpp)
