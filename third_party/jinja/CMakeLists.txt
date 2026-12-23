add_library(tfcpp-jinja STATIC
    json.cpp
    unicode.cpp
    jinja/lexer.cpp
    jinja/parser.cpp
    jinja/runtime.cpp
    jinja/string.cpp
    jinja/value.cpp)
target_include_directories(tfcpp-jinja SYSTEM PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" PRIVATE "${PROJECT_SOURCE_DIR}/third_party")
# An application may link llama.cpp too.
foreach(name jinja g_jinja_debug common_json common_json_value common_json_item common_json_error
        utf8_parse_result common_utf8_sequence_length common_utf8_is_complete common_parse_utf8_codepoint
        common_unicode_cpts_to_utf8 common_unicode_cpt_to_utf8)
    target_compile_definitions(tfcpp-jinja PUBLIC "${name}=tfcpp_${name}")
endforeach()
if(MSVC)
    target_compile_options(tfcpp-jinja PRIVATE /W0 /utf-8)
else()
    target_compile_options(tfcpp-jinja PRIVATE -w)
endif()
